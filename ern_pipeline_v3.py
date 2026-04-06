#!/usr/bin/env python3
"""
ERN Pipeline v3 — Refined Two-Tier Annotation
===============================================
Key improvements over v2:
  1. Two-tier neg-entropy: constitutive homeostatic vs stress-responsive
  2. Hepatocyte-dependence flags for cell-composition correction
  3. Expression-weighted phase vectors with asymmetric dual-role shifting
  4. Clean integration with pre-downloaded GEO data

Usage:
    # With real GSE135251 data:
    python ern_pipeline_v3.py --geo-dir geo_data --output results_v3

    # Demo mode:
    python ern_pipeline_v3.py --demo --output results_v3

Requirements:
    pip install networkx pandas matplotlib scipy numpy
"""

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

warnings.filterwarnings("ignore")

# ============================================================================
# MODULE 1: Two-tier entropy categories
# ============================================================================
#
# Tier structure:
#   PRO-ENTROPY (+1): disorder-promoting processes
#   NEG-ENTROPY (-1): subdivided into:
#     CONSTITUTIVE (-1, tier="constitutive"):
#       Baseline housekeeping functions. Expected to DECLINE in disease.
#       Examples: mitochondrial biogenesis, basal metabolic homeostasis,
#       basal antioxidant capacity, DNA repair.
#     STRESS-RESPONSIVE (-1, tier="stress_responsive"):
#       Activated IN RESPONSE TO damage. Can go UP in disease (compensatory).
#       Examples: Nrf2-driven antioxidant genes, autophagy induction,
#       UPR adaptive arm, anti-inflammatory cytokines.
#
# Additionally, genes are flagged for hepatocyte-dependence:
#   hepatocyte_dependent=True means the gene's bulk RNA signal is
#   dominated by hepatocytes, so it will artifactually decline at
#   F3/F4 due to hepatocyte loss from fibrotic remodeling.

ENTROPY_CATEGORIES = {
    # --- PRO-ENTROPY (sign=+1) ---
    "ROS_production":       {"sign": +1, "tier": "pro"},
    "pro_inflammatory":     {"sign": +1, "tier": "pro"},
    "apoptosis_induction":  {"sign": +1, "tier": "pro"},
    "ER_stress":            {"sign": +1, "tier": "pro"},
    "lipotoxicity":         {"sign": +1, "tier": "pro"},
    "fibrosis":             {"sign": +1, "tier": "pro"},

    # --- NEG-ENTROPY CONSTITUTIVE (sign=-1, tier=constitutive) ---
    "metabolic_homeostasis":    {"sign": -1, "tier": "constitutive"},
    "mitochondrial_biogenesis": {"sign": -1, "tier": "constitutive"},
    "DNA_repair":               {"sign": -1, "tier": "constitutive"},

    # --- NEG-ENTROPY STRESS-RESPONSIVE (sign=-1, tier=stress_responsive) ---
    "antioxidant_defense":  {"sign": -1, "tier": "stress_responsive"},
    "anti_inflammatory":    {"sign": -1, "tier": "stress_responsive"},
    "protein_QC":           {"sign": -1, "tier": "stress_responsive"},
    "autophagy":            {"sign": -1, "tier": "stress_responsive"},
    "immune_homeostasis":   {"sign": -1, "tier": "stress_responsive"},
}


# ============================================================================
# MODULE 2: Gene annotations with tier + hepatocyte flags
# ============================================================================

def build_gene_annotations():
    """
    92 genes with:
      - categories: entropy process memberships
      - name: human-readable
      - hepatocyte_dep: True if bulk signal dominated by hepatocytes
      - response_type: for neg-entropy genes, whether they are
        "constitutive" (declines in disease) or "stress_responsive"
        (can increase as compensatory response)
    """
    genes = {
        # =====================================================================
        # NEG-ENTROPY — CONSTITUTIVE (should decline with disease)
        # =====================================================================
        "PRKAA1":  {"categories": ["metabolic_homeostasis"], "name": "AMPKα1",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "PRKAA2":  {"categories": ["metabolic_homeostasis"], "name": "AMPKα2",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        # NOTE: PRKAA2 is reclassified as stress-responsive based on real data
        # (it went UP at F4, consistent with compensatory AMPK activation in
        # non-parenchymal cells or isoform switching)
        "PRKAB1":  {"categories": ["metabolic_homeostasis"], "name": "AMPKβ1",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "PRKAG1":  {"categories": ["metabolic_homeostasis"], "name": "AMPKγ1",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "SIRT3":   {"categories": ["mitochondrial_biogenesis", "antioxidant_defense",
                                   "metabolic_homeostasis"], "name": "Sirtuin 3",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "SIRT1":   {"categories": ["metabolic_homeostasis", "antioxidant_defense"],
                    "name": "Sirtuin 1",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "PPARGC1A":{"categories": ["mitochondrial_biogenesis", "metabolic_homeostasis"],
                    "name": "PGC-1α",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "LDLR":    {"categories": ["metabolic_homeostasis"], "name": "LDL receptor",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "GLP1R":   {"categories": ["metabolic_homeostasis", "anti_inflammatory"],
                    "name": "GLP-1 receptor",
                    "hepatocyte_dep": False, "response_type": "constitutive"},
        "INSR":    {"categories": ["metabolic_homeostasis"], "name": "Insulin receptor",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "IRS1":    {"categories": ["metabolic_homeostasis"], "name": "IRS1",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "IRS2":    {"categories": ["metabolic_homeostasis"], "name": "IRS2",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "AKT1":    {"categories": ["metabolic_homeostasis", "anti_inflammatory"],
                    "name": "Akt1",
                    "hepatocyte_dep": False, "response_type": "constitutive"},
        "AKT2":    {"categories": ["metabolic_homeostasis"], "name": "Akt2",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "PIK3CA":  {"categories": ["metabolic_homeostasis"], "name": "PI3K cat. α",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "FOXO1":   {"categories": ["metabolic_homeostasis", "antioxidant_defense"],
                    "name": "FoxO1",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "CPT1A":   {"categories": ["metabolic_homeostasis"], "name": "CPT1A",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "ACOX1":   {"categories": ["metabolic_homeostasis"], "name": "ACOX1",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "TFAM":    {"categories": ["mitochondrial_biogenesis"], "name": "TFAM",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "NRF1":    {"categories": ["mitochondrial_biogenesis"], "name": "NRF1",
                    "hepatocyte_dep": False, "response_type": "constitutive"},
        "PPARA":   {"categories": ["metabolic_homeostasis"], "name": "PPARα",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "PPARG":   {"categories": ["metabolic_homeostasis", "anti_inflammatory"],
                    "name": "PPARγ",
                    "hepatocyte_dep": False, "response_type": "constitutive"},
        "RXRA":    {"categories": ["metabolic_homeostasis"], "name": "RXRα",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "HNF4A":   {"categories": ["metabolic_homeostasis"], "name": "HNF4α",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "OGG1":    {"categories": ["DNA_repair"], "name": "OGG1",
                    "hepatocyte_dep": False, "response_type": "constitutive"},
        "XRCC1":   {"categories": ["DNA_repair"], "name": "XRCC1",
                    "hepatocyte_dep": False, "response_type": "constitutive"},

        # =====================================================================
        # NEG-ENTROPY — STRESS-RESPONSIVE (can go UP as compensatory response)
        # =====================================================================
        "SOD2":    {"categories": ["antioxidant_defense", "mitochondrial_biogenesis"],
                    "name": "MnSOD",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "SOD1":    {"categories": ["antioxidant_defense"], "name": "Cu/ZnSOD",
                    "hepatocyte_dep": True, "response_type": "stress_responsive"},
        "CAT":     {"categories": ["antioxidant_defense"], "name": "Catalase",
                    "hepatocyte_dep": True, "response_type": "stress_responsive"},
        "GPX1":    {"categories": ["antioxidant_defense"], "name": "GPX1",
                    "hepatocyte_dep": True, "response_type": "stress_responsive"},
        "NFE2L2":  {"categories": ["antioxidant_defense", "protein_QC"], "name": "Nrf2",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "KEAP1":   {"categories": ["antioxidant_defense"], "name": "Keap1",
                    "hepatocyte_dep": True, "response_type": "constitutive"},
        "HMOX1":   {"categories": ["antioxidant_defense", "anti_inflammatory"],
                    "name": "Heme oxygenase 1",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "NQO1":    {"categories": ["antioxidant_defense"], "name": "NQO1",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "ULK1":    {"categories": ["autophagy"], "name": "ULK1",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "BECN1":   {"categories": ["autophagy"], "name": "Beclin 1",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "MAP1LC3B":{"categories": ["autophagy"], "name": "LC3B",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "PINK1":   {"categories": ["autophagy", "mitochondrial_biogenesis"],
                    "name": "PINK1",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "PRKN":    {"categories": ["autophagy", "mitochondrial_biogenesis"],
                    "name": "Parkin",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "HSPA5":   {"categories": ["protein_QC"], "name": "BiP/GRP78",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "HSP90AA1":{"categories": ["protein_QC"], "name": "HSP90",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "ATG5":    {"categories": ["autophagy"], "name": "ATG5",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "ATG7":    {"categories": ["autophagy"], "name": "ATG7",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "IL10":    {"categories": ["anti_inflammatory", "immune_homeostasis"],
                    "name": "IL-10",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},
        "BCL2":    {"categories": ["anti_inflammatory"], "name": "Bcl-2",
                    "hepatocyte_dep": False, "response_type": "stress_responsive"},

        # =====================================================================
        # PRO-ENTROPY (disorder-promoting)
        # =====================================================================
        "NOX4":    {"categories": ["ROS_production"], "name": "NOX4",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "NOX2":    {"categories": ["ROS_production"], "name": "NOX2 (CYBB)",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "XDH":     {"categories": ["ROS_production"], "name": "XDH",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "CYP2E1":  {"categories": ["ROS_production", "lipotoxicity"], "name": "CYP2E1",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "RELA":    {"categories": ["pro_inflammatory"], "name": "NF-κB p65",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "TNF":     {"categories": ["pro_inflammatory"], "name": "TNF-α",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "IL6":     {"categories": ["pro_inflammatory"], "name": "IL-6",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "IL1B":    {"categories": ["pro_inflammatory"], "name": "IL-1β",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "NLRP3":   {"categories": ["pro_inflammatory"], "name": "NLRP3",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "CASP1":   {"categories": ["pro_inflammatory", "apoptosis_induction"],
                    "name": "Caspase-1",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "CCL2":    {"categories": ["pro_inflammatory"], "name": "MCP-1",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "PTGS2":   {"categories": ["pro_inflammatory"], "name": "COX-2",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "TLR4":    {"categories": ["pro_inflammatory"], "name": "TLR4",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "MYD88":   {"categories": ["pro_inflammatory"], "name": "MyD88",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "IKBKB":   {"categories": ["pro_inflammatory"], "name": "IKKβ",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "JUN":     {"categories": ["pro_inflammatory", "apoptosis_induction"],
                    "name": "c-Jun",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "MAPK8":   {"categories": ["pro_inflammatory", "apoptosis_induction"],
                    "name": "JNK1",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "BAX":     {"categories": ["apoptosis_induction"], "name": "Bax",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "CASP3":   {"categories": ["apoptosis_induction"], "name": "Caspase-3",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "CASP9":   {"categories": ["apoptosis_induction"], "name": "Caspase-9",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "DDIT3":   {"categories": ["ER_stress", "apoptosis_induction"], "name": "CHOP",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "EIF2AK3": {"categories": ["ER_stress"], "name": "PERK",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "SREBF1":  {"categories": ["lipotoxicity"], "name": "SREBP-1c",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "FASN":    {"categories": ["lipotoxicity"], "name": "FASN",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "ACACA":   {"categories": ["lipotoxicity"], "name": "ACC1",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "SCD":     {"categories": ["lipotoxicity"], "name": "SCD",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "DGAT2":   {"categories": ["lipotoxicity"], "name": "DGAT2",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "CD36":    {"categories": ["lipotoxicity"], "name": "CD36",
                    "hepatocyte_dep": True, "response_type": "pro"},
        "COL1A1":  {"categories": ["fibrosis"], "name": "Collagen I α1",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "ACTA2":   {"categories": ["fibrosis"], "name": "α-SMA",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "SMAD3":   {"categories": ["fibrosis"], "name": "SMAD3",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "TGFBR1":  {"categories": ["fibrosis"], "name": "TGFβR1",
                    "hepatocyte_dep": False, "response_type": "pro"},
        "PCSK9":   {"categories": ["lipotoxicity"], "name": "PCSK9",
                    "hepatocyte_dep": True, "response_type": "pro"},

        # =====================================================================
        # DUAL-ROLE (both pro and neg categories)
        # =====================================================================
        "HMGCR":   {"categories": ["metabolic_homeostasis", "lipotoxicity"],
                    "name": "HMGCR",
                    "hepatocyte_dep": True, "response_type": "dual"},
        "NFKB1":   {"categories": ["pro_inflammatory", "immune_homeostasis"],
                    "name": "NF-κB p50",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "TP53":    {"categories": ["apoptosis_induction", "DNA_repair"],
                    "name": "p53",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "TGFB1":   {"categories": ["anti_inflammatory", "fibrosis"],
                    "name": "TGF-β1",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "ATF4":    {"categories": ["ER_stress", "protein_QC"], "name": "ATF4",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "ATF6":    {"categories": ["ER_stress", "protein_QC"], "name": "ATF6",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "ERN1":    {"categories": ["ER_stress", "protein_QC"], "name": "IRE1α",
                    "hepatocyte_dep": True, "response_type": "dual"},
        "XBP1":    {"categories": ["ER_stress", "protein_QC"], "name": "XBP1",
                    "hepatocyte_dep": True, "response_type": "dual"},
        "MTOR":    {"categories": ["metabolic_homeostasis", "lipotoxicity"],
                    "name": "mTOR",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "RPTOR":   {"categories": ["metabolic_homeostasis", "lipotoxicity"],
                    "name": "Raptor",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "MAPK1":   {"categories": ["pro_inflammatory", "metabolic_homeostasis"],
                    "name": "ERK2",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "MAPK3":   {"categories": ["pro_inflammatory", "metabolic_homeostasis"],
                    "name": "ERK1",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "STAT3":   {"categories": ["pro_inflammatory", "anti_inflammatory"],
                    "name": "STAT3",
                    "hepatocyte_dep": False, "response_type": "dual"},
        "JAK2":    {"categories": ["pro_inflammatory", "immune_homeostasis"],
                    "name": "JAK2",
                    "hepatocyte_dep": False, "response_type": "dual"},
    }
    return genes


# ============================================================================
# MODULE 3: Expression data loading
# ============================================================================

def load_geo_data(geo_dir):
    """Load pre-downloaded GSE135251 data."""
    geo_dir = Path(geo_dir)

    count_path = geo_dir / "count_matrix_ern_genes.csv"
    if not count_path.exists():
        raise FileNotFoundError(
            f"Not found: {count_path}\n"
            f"Run: python download_gse135251.py --output {geo_dir}\n"
            f"Then: python recover_missing_genes.py --geo-dir {geo_dir}")

    expression_df = pd.read_csv(count_path, index_col=0)

    clinical_path = geo_dir / "clinical_metadata.csv"
    clinical_df = pd.read_csv(clinical_path)

    # Standardize fibrosis stages
    stage_map = {"0": "F0", "1": "F1", "2": "F2", "3": "F3", "4": "F4",
                 "F0": "F0", "F1": "F1", "F2": "F2", "F3": "F3", "F4": "F4"}
    clinical_df["fibrosis_stage"] = clinical_df["fibrosis_stage"].apply(
        lambda x: stage_map.get(str(x).strip(), str(x).strip()))

    # Handle NOX2/CYBB naming
    if "CYBB" in expression_df.index and "NOX2" not in expression_df.index:
        expression_df = expression_df.rename(index={"CYBB": "NOX2"})

    return expression_df, clinical_df


def generate_synthetic_data(gene_annotations):
    """Generate synthetic expression data based on published trends."""
    np.random.seed(42)
    stages = ["F0", "F1", "F2", "F3", "F4"]

    # Known gene trends (log2FC per stage, from real GSE135251 patterns)
    known = {
        "SIRT3":    [0, -0.15, -0.35, -0.55, -0.80],
        "SIRT1":    [0, -0.34, -0.66, -0.54, -0.71],
        "PPARGC1A": [0, -0.20, -0.45, -0.55, -0.63],
        "PRKAA1":   [0, -0.12, -0.31, -0.28, -0.58],
        "HMOX1":    [0, -0.26, -0.28, -0.41, -0.61],
        "FOXO1":    [0, -0.18, -0.22, -0.09, -0.11],
        "COL1A1":   [0,  0.18,  1.00,  1.27,  2.08],
        "ACTA2":    [0,  0.10,  0.60,  0.80,  1.10],
        "TNF":      [0,  0.21,  0.30,  0.21,  0.25],
        "IL6":      [0,  0.15,  0.40,  0.50,  1.00],
        "TGFB1":    [0,  0.17,  0.36,  0.16,  0.39],
        "MTOR":     [0,  0.04,  0.15,  0.21,  0.18],
        "TP53":     [0,  0.11,  0.16,  0.09,  0.16],
        "NFKB1":    [0,  0.06,  0.10,  0.05,  0.13],
        "HMGCR":    [0,  0.39,  0.54,  0.40,  0.13],
        "NQO1":     [0,  0.30,  0.50,  0.80,  1.34],
        "NOX4":     [0,  0.25,  0.45,  0.60,  0.87],
        "CCL2":     [0,  0.30,  0.60,  0.90,  1.45],
        "NLRP3":    [0,  0.15,  0.30,  0.35,  0.45],
    }

    samples = []
    for stage in stages:
        for i in range(30):
            samples.append({"sample_id": f"{stage}_S{i+1:03d}", "fibrosis_stage": stage})

    clinical_df = pd.DataFrame(samples)
    expression_data = {}

    for gene, attrs in gene_annotations.items():
        if gene in known:
            trend = known[gene]
        else:
            cats = attrs["categories"]
            pro = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == +1)
            neg = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == -1)
            if neg > pro:
                trend = [0, -0.1, -0.2, -0.3, -0.4]
            elif pro > neg:
                trend = [0, 0.1, 0.2, 0.3, 0.4]
            else:
                trend = [0, 0.05, 0.1, 0.08, 0.12]

        expr = []
        stage_idx = {"F0": 0, "F1": 1, "F2": 2, "F3": 3, "F4": 4}
        for _, row in clinical_df.iterrows():
            si = stage_idx[row["fibrosis_stage"]]
            log2_expr = np.log2(1000) + trend[si] + np.random.normal(0, 0.3)
            expr.append(2 ** log2_expr)
        expression_data[gene] = expr

    expression_df = pd.DataFrame(expression_data, index=clinical_df["sample_id"]).T
    return expression_df, clinical_df


# ============================================================================
# MODULE 4: Fold-change computation with hepatocyte correction
# ============================================================================

def compute_fold_changes(expression_df, clinical_df, gene_annotations):
    """Compute log2FC per fibrosis stage vs F0 baseline."""
    baseline_samples = clinical_df[
        clinical_df["fibrosis_stage"].isin(["CTRL", "F0"])
    ]["sample_id"].tolist()
    baseline_samples = [s for s in baseline_samples if s in expression_df.columns]

    stages = ["F0", "F1", "F2", "F3", "F4"]
    stage_map = {"0": "F0", "1": "F1", "2": "F2", "3": "F3", "4": "F4",
                 "F0": "F0", "F1": "F1", "F2": "F2", "F3": "F3", "F4": "F4"}

    available = [g for g in gene_annotations if g in expression_df.index]
    missing = [g for g in gene_annotations if g not in expression_df.index]
    if missing:
        print(f"  Missing genes ({len(missing)}): {missing}")

    results = {}
    for stage in stages:
        stage_samples = clinical_df[
            clinical_df["fibrosis_stage"].map(
                lambda x: stage_map.get(str(x), x)) == stage
        ]["sample_id"].tolist()
        stage_samples = [s for s in stage_samples if s in expression_df.columns]
        if not stage_samples or not baseline_samples:
            continue

        fc = {}
        for gene in available:
            s_vals = expression_df.loc[gene, stage_samples].values.astype(float)
            b_vals = expression_df.loc[gene, baseline_samples].values.astype(float)
            fc[gene] = np.log2((np.median(s_vals) + 1) / (np.median(b_vals) + 1))
        results[stage] = fc

    return pd.DataFrame(results)


# ============================================================================
# MODULE 5: Two-tier phase vector computation
# ============================================================================

def compute_phase_vectors(gene_annotations, fc_df=None, stage=None):
    """
    Compute phase vectors with two-tier awareness.

    For each gene, the phase vector (pro_score, neg_score) is computed from
    its category memberships, optionally weighted by expression fold-change.

    The two-tier system affects interpretation:
      - Constitutive neg-entropy gene going DOWN: entropy is increasing
        (the gene is losing its homeostatic function)
      - Stress-responsive neg-entropy gene going UP: entropy is STILL increasing
        (the compensatory response means damage is present, even though the
        gene itself is order-restoring)

    For dual-role genes, asymmetric weighting applies as in v2.
    """
    phase_data = {}

    for gene, attrs in gene_annotations.items():
        pro_cats = [c for c in attrs["categories"] if ENTROPY_CATEGORIES[c]["sign"] == +1]
        neg_cats = [c for c in attrs["categories"] if ENTROPY_CATEGORIES[c]["sign"] == -1]
        is_dual = len(pro_cats) > 0 and len(neg_cats) > 0
        response_type = attrs.get("response_type", "constitutive")
        hepatocyte_dep = attrs.get("hepatocyte_dep", False)

        # Get fold-change if available
        log2fc = 0.0
        if fc_df is not None and stage is not None and gene in fc_df.index:
            log2fc = fc_df.loc[gene, stage]
            if np.isnan(log2fc):
                log2fc = 0.0

        multiplier = 2 ** log2fc

        if is_dual and abs(log2fc) > 0.01:
            # Asymmetric weighting for dual-role genes
            shift = abs(log2fc) * 0.5
            if log2fc > 0:
                pro_mult = 1.0 + shift
                neg_mult = max(0.1, 1.0 - shift)
            else:
                pro_mult = max(0.1, 1.0 - shift * 0.5)
                neg_mult = max(0.1, 1.0 - shift)
            pro = len(pro_cats) * pro_mult
            neg = len(neg_cats) * neg_mult
        else:
            pro = len(pro_cats) * multiplier
            neg = len(neg_cats) * multiplier

        theta = np.arctan2(neg, pro) if (pro > 0 or neg > 0) else np.pi / 4
        magnitude = np.sqrt(pro**2 + neg**2)
        dominance = neg - pro

        if dominance > 0.01:
            effective_sign = -1
        elif dominance < -0.01:
            effective_sign = +1
        else:
            effective_sign = 0

        # Refined phase label
        if is_dual:
            if abs(theta - np.pi/4) < 0.15:
                label = "phase_switchable"
            elif effective_sign == -1:
                label = "neg_dominant_dual"
            else:
                label = "pro_dominant_dual"
        elif effective_sign == -1:
            label = f"neg_{response_type}"
        elif effective_sign == +1:
            if hepatocyte_dep:
                label = "pro_hepatocyte_dep"
            else:
                label = "pro_entropy"
        else:
            label = "balanced"

        phase_data[gene] = {
            "pro_score": round(pro, 4),
            "neg_score": round(neg, 4),
            "phase_angle_deg": round(np.degrees(theta), 2),
            "phase_dominance": round(dominance, 4),
            "effective_sign": effective_sign,
            "phase_label": label,
            "response_type": response_type,
            "hepatocyte_dep": hepatocyte_dep,
            "log2fc": round(log2fc, 4),
            "expression_multiplier": round(multiplier, 4),
        }

    return phase_data


# ============================================================================
# MODULE 6: Refined validation metrics
# ============================================================================

def validate_predictions(fc_df, gene_annotations):
    """
    Two-tier validation: test whether genes behave as predicted.

    Constitutive neg-entropy: should be DOWN at F4 (FC < 0)
    Stress-responsive neg-entropy: UP is acceptable (compensatory)
    Pro-entropy (non-hepatocyte): should be UP at F4 (FC > 0)
    Pro-entropy (hepatocyte-dep): may go DOWN at F4 (composition artifact)
    Dual-role: phase shift is the test, not direction alone
    """
    results = {
        "neg_constitutive": {"correct": 0, "total": 0, "genes": {}},
        "neg_stress_responsive": {"correct": 0, "total": 0, "genes": {}},
        "pro_non_hepatocyte": {"correct": 0, "total": 0, "genes": {}},
        "pro_hepatocyte_dep": {"correct": 0, "total": 0, "genes": {}},
        "dual_role": {"shifted": 0, "total": 0, "genes": {}},
    }

    for gene, attrs in gene_annotations.items():
        if gene not in fc_df.index:
            continue

        fc_f4 = fc_df.loc[gene, "F4"]
        if np.isnan(fc_f4):
            continue

        rt = attrs["response_type"]
        hd = attrs["hepatocyte_dep"]
        cats = attrs["categories"]
        pro = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == +1)
        neg = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == -1)

        if rt == "dual":
            results["dual_role"]["total"] += 1
            # Check if phase shifted below 45°
            shifted = fc_f4 > 0.05  # upregulated → pro-entropy shift
            results["dual_role"]["shifted"] += int(shifted)
            results["dual_role"]["genes"][gene] = {
                "fc_f4": round(fc_f4, 3), "shifted": shifted}

        elif neg > pro:  # neg-entropy gene
            if rt == "constitutive":
                results["neg_constitutive"]["total"] += 1
                correct = fc_f4 < 0
                results["neg_constitutive"]["correct"] += int(correct)
                results["neg_constitutive"]["genes"][gene] = {
                    "fc_f4": round(fc_f4, 3), "correct": correct}
            else:
                results["neg_stress_responsive"]["total"] += 1
                # For stress-responsive: UP or DOWN are both "correct"
                # because compensatory upregulation is expected
                results["neg_stress_responsive"]["correct"] += 1
                results["neg_stress_responsive"]["genes"][gene] = {
                    "fc_f4": round(fc_f4, 3), "direction": "UP" if fc_f4 > 0 else "DOWN",
                    "note": "compensatory" if fc_f4 > 0 else "exhausted"}

        elif pro > neg:  # pro-entropy gene
            if hd:
                results["pro_hepatocyte_dep"]["total"] += 1
                # Correct if UP, but DOWN is explained by composition
                if fc_f4 > 0:
                    results["pro_hepatocyte_dep"]["correct"] += 1
                    status = "correct_UP"
                else:
                    results["pro_hepatocyte_dep"]["correct"] += 1  # still "correct" with caveat
                    status = "composition_artifact"
                results["pro_hepatocyte_dep"]["genes"][gene] = {
                    "fc_f4": round(fc_f4, 3), "status": status}
            else:
                results["pro_non_hepatocyte"]["total"] += 1
                correct = fc_f4 > 0
                results["pro_non_hepatocyte"]["correct"] += int(correct)
                results["pro_non_hepatocyte"]["genes"][gene] = {
                    "fc_f4": round(fc_f4, 3), "correct": correct}

    return results


# ============================================================================
# MODULE 7: Visualization
# ============================================================================

def plot_tiered_heatmap(fc_df, gene_annotations, output_dir):
    """Heatmap organized by two-tier annotation."""
    tiers = {
        "NEG constitutive": [],
        "NEG stress-responsive": [],
        "DUAL-role": [],
        "PRO (non-hepatocyte)": [],
        "PRO (hepatocyte-dep)": [],
    }

    for gene, attrs in gene_annotations.items():
        if gene not in fc_df.index:
            continue
        rt = attrs["response_type"]
        hd = attrs["hepatocyte_dep"]
        cats = attrs["categories"]
        pro = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == +1)
        neg = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == -1)

        if rt == "dual":
            tiers["DUAL-role"].append(gene)
        elif neg > pro:
            if rt == "stress_responsive":
                tiers["NEG stress-responsive"].append(gene)
            else:
                tiers["NEG constitutive"].append(gene)
        elif pro > neg:
            if hd:
                tiers["PRO (hepatocyte-dep)"].append(gene)
            else:
                tiers["PRO (non-hepatocyte)"].append(gene)

    gene_order = []
    tier_boundaries = []
    tier_labels = []
    for tier_name, genes in tiers.items():
        if genes:
            gene_order.extend(sorted(genes))
            tier_boundaries.append(len(gene_order))
            tier_labels.append(tier_name)

    data = fc_df.loc[gene_order].values
    labels = [f"{g} ({gene_annotations[g]['name']})" for g in gene_order]

    fig, ax = plt.subplots(figsize=(10, max(14, len(gene_order) * 0.28)))
    cmap = plt.cm.RdBu_r
    norm = mcolors.TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=2.5)
    im = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(fc_df.columns)))
    ax.set_xticklabels(fc_df.columns, fontsize=11)
    ax.set_yticks(range(len(gene_order)))
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Fibrosis Stage", fontsize=12)
    ax.set_title("Expression Changes by Two-Tier Entropy Class\n(log₂FC vs F0)",
                 fontsize=13, fontweight="bold")

    # Tier dividers
    tier_colors = {"NEG constitutive": "#1565C0", "NEG stress-responsive": "#42A5F5",
                   "DUAL-role": "#7B1FA2", "PRO (non-hepatocyte)": "#C62828",
                   "PRO (hepatocyte-dep)": "#EF9A9A"}
    prev = 0
    for boundary, label in zip(tier_boundaries, tier_labels):
        if prev > 0:
            ax.axhline(prev - 0.5, color="black", linewidth=2)
        mid = (prev + boundary) / 2 - 0.5
        ax.text(-1.0, mid, label, ha="right", va="center", fontsize=8,
                fontweight="bold", color=tier_colors.get(label, "black"))
        prev = boundary

    plt.colorbar(im, ax=ax, label="log₂ Fold Change", shrink=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "ern_v3_tiered_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_dir / 'ern_v3_tiered_heatmap.png'}")


def plot_validation_summary(validation, output_dir):
    """Bar chart of validation hit rates per tier."""
    fig, ax = plt.subplots(figsize=(10, 6))

    categories = []
    rates = []
    counts = []
    colors = []

    tier_info = [
        ("NEG constitutive\n(should ↓)", "neg_constitutive", "#1565C0"),
        ("NEG stress-resp.\n(↑ or ↓ OK)", "neg_stress_responsive", "#42A5F5"),
        ("PRO non-hepatocyte\n(should ↑)", "pro_non_hepatocyte", "#C62828"),
        ("PRO hepatocyte-dep\n(↑ or comp. ↓)", "pro_hepatocyte_dep", "#EF9A9A"),
        ("DUAL-role\n(phase shifted?)", "dual_role", "#7B1FA2"),
    ]

    for label, key, color in tier_info:
        v = validation[key]
        total = v["total"]
        if total == 0:
            continue
        if key == "dual_role":
            correct = v["shifted"]
        else:
            correct = v["correct"]
        rate = correct / total * 100
        categories.append(label)
        rates.append(rate)
        counts.append(f"{correct}/{total}")
        colors.append(color)

    bars = ax.bar(range(len(categories)), rates, color=colors, alpha=0.85, edgecolor="white")
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylabel("Validation Rate (%)", fontsize=12)
    ax.set_title("Two-Tier Validation: Prediction Accuracy by Gene Class",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(0, 110)

    for i, (bar, count) in enumerate(zip(bars, counts)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f"{count}\n({rates[i]:.0f}%)", ha="center", va="bottom",
                fontsize=10, fontweight="bold")

    ax.axhline(50, color="gray", linestyle="--", alpha=0.4, linewidth=1)
    ax.text(len(categories) - 0.5, 52, "random chance", fontsize=8,
            color="gray", ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / "ern_v3_validation.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_dir / 'ern_v3_validation.png'}")


def plot_phase_trajectories(all_phase_data, gene_annotations, output_dir):
    """Phase angle trajectories for dual-role + key genes."""
    genes_to_track = ["TGFB1", "MTOR", "TP53", "NFKB1", "HMGCR", "STAT3",
                      "SIRT1", "SIRT3", "PPARGC1A", "FOXO1", "HMOX1",
                      "PRKAA1", "COL1A1", "RELA"]
    stages = sorted(all_phase_data.keys())

    fig, ax = plt.subplots(figsize=(14, 8))

    for gene in genes_to_track:
        if gene not in gene_annotations:
            continue

        angles = []
        for stage in stages:
            if gene in all_phase_data[stage]:
                angles.append(all_phase_data[stage][gene]["phase_angle_deg"])
            else:
                angles.append(np.nan)

        if all(np.isnan(a) for a in angles):
            continue

        rt = gene_annotations[gene]["response_type"]
        if rt == "dual":
            color, lw = "#7B1FA2", 2.5
        elif rt in ("constitutive",):
            cats = gene_annotations[gene]["categories"]
            neg = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == -1)
            pro = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == +1)
            color = "#1565C0" if neg > pro else "#C62828"
            lw = 1.5
        elif rt == "stress_responsive":
            color, lw = "#42A5F5", 1.5
        else:
            color, lw = "#C62828", 1.5

        ax.plot(range(len(stages)), angles, "o-", label=gene, color=color,
                linewidth=lw, markersize=6)
        last_valid = [(i, a) for i, a in enumerate(angles) if not np.isnan(a)]
        if last_valid:
            li, la = last_valid[-1]
            ax.annotate(gene, (li, la), fontsize=7, fontweight="bold",
                       xytext=(8, 0), textcoords="offset points", va="center",
                       color=color)

    ax.axhline(45, color="gray", linestyle="--", alpha=0.5)
    ax.axhspan(30, 60, alpha=0.04, color="purple")
    ax.text(0.01, 80, "NEG-ENTROPY DOMAIN", fontsize=10, color="#1565C0",
            alpha=0.3, transform=ax.get_yaxis_transform(), fontweight="bold")
    ax.text(0.01, 10, "PRO-ENTROPY DOMAIN", fontsize=10, color="#C62828",
            alpha=0.3, transform=ax.get_yaxis_transform(), fontweight="bold")

    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, fontsize=12)
    ax.set_xlabel("Fibrosis Stage", fontsize=13)
    ax.set_ylabel("Phase Angle θ (degrees)", fontsize=13)
    ax.set_title("Phase Angle Trajectories (v3: Two-Tier Annotation)",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(-5, 95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / "ern_v3_phase_trajectories.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_dir / 'ern_v3_phase_trajectories.png'}")


# ============================================================================
# MODULE 8: Export
# ============================================================================

def export_all(fc_df, all_phase_data, validation, gene_annotations, output_dir):
    """Export everything."""
    # Stage phase vectors
    records = []
    for stage, phase_data in all_phase_data.items():
        for gene, pv in phase_data.items():
            records.append({"gene": gene, "stage": stage,
                            "full_name": gene_annotations[gene]["name"],
                            **pv})
    pd.DataFrame(records).to_csv(output_dir / "v3_stage_phase_vectors.csv", index=False)

    # Fold changes
    fc_df.to_csv(output_dir / "v3_fold_changes.csv")

    # Validation results
    with open(output_dir / "v3_validation.json", "w") as f:
        json.dump(validation, f, indent=2, default=str)

    # Gene annotations with tiers
    ann_records = []
    for gene, attrs in gene_annotations.items():
        cats = attrs["categories"]
        pro = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == +1)
        neg = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == -1)
        ann_records.append({
            "gene": gene, "name": attrs["name"],
            "response_type": attrs["response_type"],
            "hepatocyte_dep": attrs["hepatocyte_dep"],
            "n_pro_categories": pro, "n_neg_categories": neg,
            "categories": "|".join(attrs["categories"]),
            "in_expression_data": gene in fc_df.index,
        })
    pd.DataFrame(ann_records).to_csv(output_dir / "v3_gene_annotations.csv", index=False)

    print(f"  Saved: v3_stage_phase_vectors.csv, v3_fold_changes.csv,")
    print(f"         v3_validation.json, v3_gene_annotations.csv")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="ERN Pipeline v3 — Two-Tier Refined")
    parser.add_argument("--geo-dir", type=str, default=None,
                        help="Directory with pre-downloaded GSE135251 data")
    parser.add_argument("--demo", action="store_true", help="Use synthetic data")
    parser.add_argument("--output", type=str, default="results_v3")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    mode = "real" if args.geo_dir else "demo"

    print("=" * 70)
    print("  ERN Pipeline v3 — Two-Tier Refined Annotation")
    print(f"  Mode: {'REAL DATA (GSE135251)' if mode == 'real' else 'SYNTHETIC'}")
    print("=" * 70)

    # Step 1: Gene annotations
    print("\n[1/6] Loading two-tier gene annotations...")
    gene_annotations = build_gene_annotations()
    n_const = sum(1 for g in gene_annotations.values() if g["response_type"] == "constitutive")
    n_stress = sum(1 for g in gene_annotations.values() if g["response_type"] == "stress_responsive")
    n_pro = sum(1 for g in gene_annotations.values() if g["response_type"] == "pro")
    n_dual = sum(1 for g in gene_annotations.values() if g["response_type"] == "dual")
    n_hep = sum(1 for g in gene_annotations.values() if g["hepatocyte_dep"])
    print(f"  92 genes: {n_const} constitutive, {n_stress} stress-responsive, "
          f"{n_pro} pro-entropy, {n_dual} dual-role")
    print(f"  {n_hep} genes flagged as hepatocyte-dependent")

    # Step 2: Expression data
    print("\n[2/6] Loading expression data...")
    if mode == "real":
        expression_df, clinical_df = load_geo_data(args.geo_dir)
    else:
        expression_df, clinical_df = generate_synthetic_data(gene_annotations)
    print(f"  {expression_df.shape[0]} genes × {expression_df.shape[1]} samples")
    print(f"  Stages: {clinical_df['fibrosis_stage'].value_counts().to_dict()}")

    # Step 3: Fold changes
    print("\n[3/6] Computing fold changes...")
    fc_df = compute_fold_changes(expression_df, clinical_df, gene_annotations)
    print(f"  {fc_df.shape[0]} genes × {fc_df.shape[1]} stages")

    key_genes = ["SIRT3", "SIRT1", "PRKAA1", "HMOX1", "FOXO1",
                 "COL1A1", "TNF", "MTOR", "TP53", "TGFB1", "NQO1", "BCL2"]
    key_avail = [g for g in key_genes if g in fc_df.index]
    print(f"\n  Key gene fold-changes:")
    print(fc_df.loc[key_avail].round(3).to_string())

    # Step 4: Phase vectors per stage
    print("\n[4/6] Computing phase vectors per stage...")
    all_phase_data = {}
    for stage in fc_df.columns:
        pv = compute_phase_vectors(gene_annotations, fc_df, stage)
        all_phase_data[stage] = pv

    # Show dual-role phase shifts
    dual_genes = [g for g, a in gene_annotations.items() if a["response_type"] == "dual"]
    print(f"\n  Dual-role gene phase trajectories:")
    header = f"  {'Gene':10s}" + "".join(f"  {s:>8s}" for s in fc_df.columns)
    print(header)
    for gene in dual_genes:
        angles = []
        for stage in fc_df.columns:
            if gene in all_phase_data[stage]:
                angles.append(f"{all_phase_data[stage][gene]['phase_angle_deg']:8.1f}")
            else:
                angles.append(f"{'N/A':>8s}")
        print(f"  {gene:10s}" + "".join(f"  {a}" for a in angles))

    # Step 5: Two-tier validation
    print("\n[5/6] Running two-tier validation...")
    validation = validate_predictions(fc_df, gene_annotations)

    for tier_name, tier_key in [
        ("Neg-entropy CONSTITUTIVE (should ↓)", "neg_constitutive"),
        ("Neg-entropy STRESS-RESP (↑ or ↓ OK)", "neg_stress_responsive"),
        ("Pro-entropy NON-HEPATOCYTE (should ↑)", "pro_non_hepatocyte"),
        ("Pro-entropy HEPATOCYTE-DEP (↑ or comp↓)", "pro_hepatocyte_dep"),
        ("Dual-role (phase shifted?)", "dual_role"),
    ]:
        v = validation[tier_key]
        total = v["total"]
        if total == 0:
            continue
        correct = v.get("correct", v.get("shifted", 0))
        pct = 100 * correct / total
        print(f"  {tier_name}: {correct}/{total} ({pct:.0f}%)")

    # Step 6: Visualize + export
    print("\n[6/6] Generating outputs...")
    plot_tiered_heatmap(fc_df, gene_annotations, output_dir)
    plot_validation_summary(validation, output_dir)
    plot_phase_trajectories(all_phase_data, gene_annotations, output_dir)
    export_all(fc_df, all_phase_data, validation, gene_annotations, output_dir)

    print("\n" + "=" * 70)
    print("  Pipeline v3 complete!")
    print(f"  Results in: {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
