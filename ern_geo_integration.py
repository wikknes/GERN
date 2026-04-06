#!/usr/bin/env python3
"""
ERN–GEO Integration Module
============================
Downloads GSE135251 (or simulates it for demo), computes per-stage
expression fold-changes for the 92 ERN genes, converts them into
data-driven phase weights, and re-runs the ERN pipeline per fibrosis
stage to produce stage-resolved HGM rankings.

Usage:
    # Full mode: downloads from GEO (needs internet + ~2 min)
    python ern_geo_integration.py --full

    # Demo mode: synthetic data mimicking real expression patterns
    python ern_geo_integration.py --demo

    # Specify output directory
    python ern_geo_integration.py --demo --output ern_geo_results

Requirements:
    pip install GEOparse networkx pandas matplotlib seaborn scipy numpy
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
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings("ignore")

# Import the v2 pipeline components
# (This file is self-contained but reuses the logic from ern_pipeline_v2.py)
# We inline the key functions to keep it standalone.


# ============================================================================
# PART A: ERN CORE (inlined from v2)
# ============================================================================

ENTROPY_CATEGORIES = {
    "ROS_production":           {"sign": +1},
    "pro_inflammatory":         {"sign": +1},
    "apoptosis_induction":      {"sign": +1},
    "ER_stress":                {"sign": +1},
    "lipotoxicity":             {"sign": +1},
    "fibrosis":                 {"sign": +1},
    "antioxidant_defense":      {"sign": -1},
    "anti_inflammatory":        {"sign": -1},
    "DNA_repair":               {"sign": -1},
    "protein_QC":               {"sign": -1},
    "metabolic_homeostasis":    {"sign": -1},
    "autophagy":                {"sign": -1},
    "mitochondrial_biogenesis": {"sign": -1},
    "immune_homeostasis":       {"sign": -1},
}

def build_demo_gene_annotations():
    """Curated gene annotations (same as v2 pipeline)."""
    genes = {
        "PRKAA1":  {"categories": ["metabolic_homeostasis"], "name": "AMPKα1"},
        "PRKAA2":  {"categories": ["metabolic_homeostasis"], "name": "AMPKα2"},
        "PRKAB1":  {"categories": ["metabolic_homeostasis"], "name": "AMPKβ1"},
        "PRKAG1":  {"categories": ["metabolic_homeostasis"], "name": "AMPKγ1"},
        "SIRT3":   {"categories": ["mitochondrial_biogenesis", "antioxidant_defense", "metabolic_homeostasis"], "name": "Sirtuin 3"},
        "SIRT1":   {"categories": ["metabolic_homeostasis", "antioxidant_defense"], "name": "Sirtuin 1"},
        "PPARGC1A":{"categories": ["mitochondrial_biogenesis", "metabolic_homeostasis"], "name": "PGC-1α"},
        "LDLR":    {"categories": ["metabolic_homeostasis"], "name": "LDL receptor"},
        "GLP1R":   {"categories": ["metabolic_homeostasis", "anti_inflammatory"], "name": "GLP-1 receptor"},
        "INSR":    {"categories": ["metabolic_homeostasis"], "name": "Insulin receptor"},
        "IRS1":    {"categories": ["metabolic_homeostasis"], "name": "IRS1"},
        "IRS2":    {"categories": ["metabolic_homeostasis"], "name": "IRS2"},
        "AKT1":    {"categories": ["metabolic_homeostasis", "anti_inflammatory"], "name": "Akt1"},
        "AKT2":    {"categories": ["metabolic_homeostasis"], "name": "Akt2"},
        "PIK3CA":  {"categories": ["metabolic_homeostasis"], "name": "PI3K cat. α"},
        "FOXO1":   {"categories": ["metabolic_homeostasis", "antioxidant_defense"], "name": "FoxO1"},
        "CPT1A":   {"categories": ["metabolic_homeostasis"], "name": "CPT1A"},
        "ACOX1":   {"categories": ["metabolic_homeostasis"], "name": "ACOX1"},
        "SOD2":    {"categories": ["antioxidant_defense", "mitochondrial_biogenesis"], "name": "MnSOD"},
        "SOD1":    {"categories": ["antioxidant_defense"], "name": "Cu/ZnSOD"},
        "CAT":     {"categories": ["antioxidant_defense"], "name": "Catalase"},
        "GPX1":    {"categories": ["antioxidant_defense"], "name": "GPX1"},
        "NFE2L2":  {"categories": ["antioxidant_defense", "protein_QC"], "name": "Nrf2"},
        "KEAP1":   {"categories": ["antioxidant_defense"], "name": "Keap1"},
        "HMOX1":   {"categories": ["antioxidant_defense", "anti_inflammatory"], "name": "Heme oxygenase 1"},
        "NQO1":    {"categories": ["antioxidant_defense"], "name": "NQO1"},
        "ULK1":    {"categories": ["autophagy"], "name": "ULK1"},
        "BECN1":   {"categories": ["autophagy"], "name": "Beclin 1"},
        "MAP1LC3B":{"categories": ["autophagy"], "name": "LC3B"},
        "PINK1":   {"categories": ["autophagy", "mitochondrial_biogenesis"], "name": "PINK1"},
        "PRKN":    {"categories": ["autophagy", "mitochondrial_biogenesis"], "name": "Parkin"},
        "TFAM":    {"categories": ["mitochondrial_biogenesis"], "name": "TFAM"},
        "NRF1":    {"categories": ["mitochondrial_biogenesis"], "name": "NRF1"},
        "HSPA5":   {"categories": ["protein_QC"], "name": "BiP/GRP78"},
        "HSP90AA1":{"categories": ["protein_QC"], "name": "HSP90"},
        "ATG5":    {"categories": ["autophagy"], "name": "ATG5"},
        "ATG7":    {"categories": ["autophagy"], "name": "ATG7"},
        "PPARA":   {"categories": ["metabolic_homeostasis"], "name": "PPARα"},
        "PPARG":   {"categories": ["metabolic_homeostasis", "anti_inflammatory"], "name": "PPARγ"},
        "RXRA":    {"categories": ["metabolic_homeostasis"], "name": "RXRα"},
        "HNF4A":   {"categories": ["metabolic_homeostasis"], "name": "HNF4α"},
        "IL10":    {"categories": ["anti_inflammatory", "immune_homeostasis"], "name": "IL-10"},
        "OGG1":    {"categories": ["DNA_repair"], "name": "OGG1"},
        "XRCC1":   {"categories": ["DNA_repair"], "name": "XRCC1"},
        "BCL2":    {"categories": ["anti_inflammatory"], "name": "Bcl-2"},
        "NOX4":    {"categories": ["ROS_production"], "name": "NOX4"},
        "NOX2":    {"categories": ["ROS_production"], "name": "NOX2 (CYBB)"},
        "XDH":     {"categories": ["ROS_production"], "name": "XDH"},
        "CYP2E1":  {"categories": ["ROS_production", "lipotoxicity"], "name": "CYP2E1"},
        "RELA":    {"categories": ["pro_inflammatory"], "name": "NF-κB p65"},
        "TNF":     {"categories": ["pro_inflammatory"], "name": "TNF-α"},
        "IL6":     {"categories": ["pro_inflammatory"], "name": "IL-6"},
        "IL1B":    {"categories": ["pro_inflammatory"], "name": "IL-1β"},
        "NLRP3":   {"categories": ["pro_inflammatory"], "name": "NLRP3"},
        "CASP1":   {"categories": ["pro_inflammatory", "apoptosis_induction"], "name": "Caspase-1"},
        "CCL2":    {"categories": ["pro_inflammatory"], "name": "MCP-1"},
        "PTGS2":   {"categories": ["pro_inflammatory"], "name": "COX-2"},
        "TLR4":    {"categories": ["pro_inflammatory"], "name": "TLR4"},
        "MYD88":   {"categories": ["pro_inflammatory"], "name": "MyD88"},
        "IKBKB":   {"categories": ["pro_inflammatory"], "name": "IKKβ"},
        "JUN":     {"categories": ["pro_inflammatory", "apoptosis_induction"], "name": "c-Jun"},
        "MAPK8":   {"categories": ["pro_inflammatory", "apoptosis_induction"], "name": "JNK1"},
        "BAX":     {"categories": ["apoptosis_induction"], "name": "Bax"},
        "CASP3":   {"categories": ["apoptosis_induction"], "name": "Caspase-3"},
        "CASP9":   {"categories": ["apoptosis_induction"], "name": "Caspase-9"},
        "DDIT3":   {"categories": ["ER_stress", "apoptosis_induction"], "name": "CHOP"},
        "EIF2AK3": {"categories": ["ER_stress"], "name": "PERK"},
        "SREBF1":  {"categories": ["lipotoxicity"], "name": "SREBP-1c"},
        "FASN":    {"categories": ["lipotoxicity"], "name": "FASN"},
        "ACACA":   {"categories": ["lipotoxicity"], "name": "ACC1"},
        "SCD":     {"categories": ["lipotoxicity"], "name": "SCD"},
        "DGAT2":   {"categories": ["lipotoxicity"], "name": "DGAT2"},
        "CD36":    {"categories": ["lipotoxicity"], "name": "CD36"},
        "COL1A1":  {"categories": ["fibrosis"], "name": "Collagen I α1"},
        "ACTA2":   {"categories": ["fibrosis"], "name": "α-SMA"},
        "SMAD3":   {"categories": ["fibrosis"], "name": "SMAD3"},
        "TGFBR1":  {"categories": ["fibrosis"], "name": "TGFβR1"},
        "PCSK9":   {"categories": ["lipotoxicity"], "name": "PCSK9"},
        "HMGCR":   {"categories": ["metabolic_homeostasis", "lipotoxicity"], "name": "HMGCR"},
        "NFKB1":   {"categories": ["pro_inflammatory", "immune_homeostasis"], "name": "NF-κB p50"},
        "TP53":    {"categories": ["apoptosis_induction", "DNA_repair"], "name": "p53"},
        "TGFB1":   {"categories": ["anti_inflammatory", "fibrosis"], "name": "TGF-β1"},
        "ATF4":    {"categories": ["ER_stress", "protein_QC"], "name": "ATF4"},
        "ATF6":    {"categories": ["ER_stress", "protein_QC"], "name": "ATF6"},
        "ERN1":    {"categories": ["ER_stress", "protein_QC"], "name": "IRE1α"},
        "XBP1":    {"categories": ["ER_stress", "protein_QC"], "name": "XBP1"},
        "MTOR":    {"categories": ["metabolic_homeostasis", "lipotoxicity"], "name": "mTOR"},
        "RPTOR":   {"categories": ["metabolic_homeostasis", "lipotoxicity"], "name": "Raptor"},
        "MAPK1":   {"categories": ["pro_inflammatory", "metabolic_homeostasis"], "name": "ERK2"},
        "MAPK3":   {"categories": ["pro_inflammatory", "metabolic_homeostasis"], "name": "ERK1"},
        "STAT3":   {"categories": ["pro_inflammatory", "anti_inflammatory"], "name": "STAT3"},
        "JAK2":    {"categories": ["pro_inflammatory", "immune_homeostasis"], "name": "JAK2"},
    }
    return genes


# ============================================================================
# PART B: GEO DATA DOWNLOAD (GSE135251)
# ============================================================================

def download_gse135251(cache_dir):
    """
    Download GSE135251 from GEO using GEOparse.
    Returns: (expression_df, clinical_df)

    expression_df: genes × samples (normalized counts)
    clinical_df: sample metadata with fibrosis stage
    """
    import GEOparse

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("  Downloading GSE135251 from GEO (this may take 1-2 minutes)...")
    gse = GEOparse.get_GEO(geo="GSE135251", destdir=str(cache_dir), silent=True)

    # Extract expression data
    # GSE135251 stores RNA-seq counts as supplementary files
    # We need to get the processed data
    print("  Parsing expression matrix...")

    # Get sample metadata
    samples = []
    for gsm_name, gsm in gse.gsms.items():
        meta = gsm.metadata
        chars = {}
        for c in meta.get("characteristics_ch1", []):
            if ":" in c:
                key, val = c.split(":", 1)
                chars[key.strip()] = val.strip()

        samples.append({
            "sample_id": gsm_name,
            "title": meta.get("title", [""])[0],
            "fibrosis_stage": chars.get("fibrosis stage", chars.get("fibrosis", "")),
            "nas_score": chars.get("nas", chars.get("nafld activity score", "")),
            "steatosis": chars.get("steatosis", ""),
            "lobular_inflammation": chars.get("lobular inflammation", ""),
            "ballooning": chars.get("ballooning", ""),
            "diagnosis": chars.get("diagnosis", chars.get("disease state", "")),
        })

    clinical_df = pd.DataFrame(samples)
    print(f"  Clinical metadata: {len(clinical_df)} samples")

    # Try to extract expression table from the GSE
    # GSE135251 may have expression data in supplementary files
    # If pivoted table is available:
    expr_frames = []
    for gsm_name, gsm in gse.gsms.items():
        if gsm.table is not None and len(gsm.table) > 0:
            tbl = gsm.table.copy()
            tbl = tbl.rename(columns={"VALUE": gsm_name, "ID_REF": "gene"})
            tbl = tbl.set_index("gene")[[gsm_name]]
            expr_frames.append(tbl)

    if expr_frames:
        expression_df = pd.concat(expr_frames, axis=1)
        print(f"  Expression matrix: {expression_df.shape[0]} genes × {expression_df.shape[1]} samples")
    else:
        # If individual sample tables aren't available, try supplementary files
        print("  Note: Expression data may need manual download from GEO supplementary files.")
        print("  Falling back to simulated data based on clinical metadata.")
        expression_df = None

    return expression_df, clinical_df


def download_gse135251_counts(cache_dir):
    """
    Alternative: download the raw count matrix directly from GEO supplementary.
    GSE135251 provides a processed count table as a supplementary file.

    If GEOparse doesn't extract it, use this direct approach.
    """
    import requests, gzip, io

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    count_file = cache_dir / "GSE135251_counts.txt"

    if count_file.exists():
        print(f"  Using cached count matrix: {count_file}")
        return pd.read_csv(count_file, sep="\t", index_col=0)

    # The supplementary file URL pattern for GEO
    url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE135nnn/GSE135251/suppl/GSE135251_genes.read_count_table.tsv.gz"
    print(f"  Downloading count matrix from GEO FTP...")
    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with gzip.open(io.BytesIO(resp.content), "rt") as f:
            df = pd.read_csv(f, sep="\t", index_col=0)
        df.to_csv(count_file, sep="\t")
        print(f"  Saved: {count_file}")
        return df
    except Exception as e:
        print(f"  Could not download count matrix: {e}")
        print("  You can manually download from:")
        print("  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135251")
        return None


# ============================================================================
# PART C: SYNTHETIC DATA (for demo mode)
# ============================================================================

def generate_synthetic_expression(gene_annotations, n_per_stage=30, seed=42):
    """
    Generate synthetic expression data that mimics known MASLD biology.

    The synthetic data encodes these known trends:
    - Neg-entropy genes (SIRT3, PPARGC1A, CPT1A, etc.) decrease with fibrosis
    - Pro-entropy genes (TNF, IL6, COL1A1, FASN, etc.) increase with fibrosis
    - Dual-role genes show non-monotonic patterns
    - Noise is added to mimic inter-patient variability

    Returns: (expression_df, clinical_df)
    """
    np.random.seed(seed)

    stages = ["F0", "F1", "F2", "F3", "F4"]
    stage_numeric = {"F0": 0, "F1": 1, "F2": 2, "F3": 3, "F4": 4}

    # Build sample metadata
    samples = []
    for stage in stages:
        for i in range(n_per_stage):
            samples.append({
                "sample_id": f"{stage}_S{i+1:03d}",
                "fibrosis_stage": stage,
                "stage_numeric": stage_numeric[stage],
            })

    # Also add healthy controls
    for i in range(15):
        samples.append({
            "sample_id": f"CTRL_S{i+1:03d}",
            "fibrosis_stage": "CTRL",
            "stage_numeric": -1,
        })

    clinical_df = pd.DataFrame(samples)

    # Generate expression for each gene
    # Base expression ~1000 (normalized counts), with stage-dependent trends
    expression_data = {}

    for gene, attrs in gene_annotations.items():
        cats = attrs["categories"]
        pro_cats = [c for c in cats if ENTROPY_CATEGORIES[c]["sign"] == +1]
        neg_cats = [c for c in cats if ENTROPY_CATEGORIES[c]["sign"] == -1]

        # Determine expression trend direction
        n_pro = len(pro_cats)
        n_neg = len(neg_cats)

        if n_neg > n_pro:
            # Neg-entropy gene: decreases with fibrosis
            trend_direction = -1
        elif n_pro > n_neg:
            # Pro-entropy gene: increases with fibrosis
            trend_direction = +1
        else:
            # Dual-role: non-monotonic (peaks at F2, then can go either way)
            trend_direction = 0

        expr_values = []
        for _, row in clinical_df.iterrows():
            stage = row["stage_numeric"]
            if stage == -1:  # control
                stage = 0  # same as F0

            base = 1000  # baseline expression

            # Stage-dependent effect
            if trend_direction == -1:
                # Neg-entropy: gradual decrease
                # e.g., SIRT3: 1000 → 800 → 600 → 450 → 300
                effect = -stage * 0.15  # log2 fold change per stage
            elif trend_direction == +1:
                # Pro-entropy: gradual increase
                # e.g., COL1A1: 1000 → 1300 → 1800 → 2500 → 4000
                effect = stage * 0.2
            else:
                # Dual-role: peaks at F2, then diverges
                if stage <= 2:
                    effect = stage * 0.1
                else:
                    effect = 0.2 - (stage - 2) * 0.05

            # Gene-specific known behaviors (override generic trends)
            known_trends = _get_known_gene_trend(gene)
            if known_trends is not None:
                effect = known_trends[min(stage, 4)]

            # Apply effect as log2 fold change
            log2_expr = np.log2(base) + effect

            # Add inter-patient noise (CV ~20%)
            noise = np.random.normal(0, 0.3)
            log2_expr += noise

            expr_values.append(2 ** log2_expr)

        expression_data[gene] = expr_values

    expression_df = pd.DataFrame(expression_data, index=clinical_df["sample_id"])
    expression_df = expression_df.T  # genes × samples

    return expression_df, clinical_df


def _get_known_gene_trend(gene):
    """
    Known expression trends across fibrosis stages (log2FC vs F0).
    Based on published literature from GSE135251 analyses.
    Returns dict of {stage_num: log2FC} or None if not specially curated.
    """
    # Values: approximate log2FC at each stage relative to F0
    # Source: compiled from Govaere et al. 2020, Suppli et al. 2019,
    # Haas et al. 2019, and MASLD transcriptomic literature
    trends = {
        # Strong neg-entropy decline (well-established)
        "SIRT3":    {0: 0, 1: -0.15, 2: -0.35, 3: -0.55, 4: -0.80},
        "SIRT1":    {0: 0, 1: -0.10, 2: -0.25, 3: -0.40, 4: -0.60},
        "PPARGC1A": {0: 0, 1: -0.20, 2: -0.45, 3: -0.70, 4: -1.00},
        "PPARA":    {0: 0, 1: -0.15, 2: -0.35, 3: -0.55, 4: -0.85},
        "CPT1A":    {0: 0, 1: -0.10, 2: -0.30, 3: -0.50, 4: -0.75},
        "ACOX1":    {0: 0, 1: -0.10, 2: -0.25, 3: -0.45, 4: -0.65},
        "HNF4A":    {0: 0, 1: -0.10, 2: -0.25, 3: -0.45, 4: -0.70},
        "LDLR":     {0: 0, 1: -0.05, 2: -0.15, 3: -0.25, 4: -0.40},
        "SOD2":     {0: 0, 1:  0.05, 2:  0.10, 3: -0.05, 4: -0.20},  # compensatory then decline

        # Strong pro-entropy increase
        "COL1A1":   {0: 0, 1:  0.30, 2:  0.80, 3:  1.50, 4:  2.50},
        "ACTA2":    {0: 0, 1:  0.20, 2:  0.60, 3:  1.20, 4:  2.00},
        "TGFB1":    {0: 0, 1:  0.15, 2:  0.40, 3:  0.70, 4:  1.10},
        "TNF":      {0: 0, 1:  0.15, 2:  0.35, 3:  0.50, 4:  0.65},
        "IL6":      {0: 0, 1:  0.10, 2:  0.25, 3:  0.45, 4:  0.60},
        "IL1B":     {0: 0, 1:  0.15, 2:  0.30, 3:  0.50, 4:  0.70},
        "CCL2":     {0: 0, 1:  0.20, 2:  0.45, 3:  0.65, 4:  0.80},
        "CD36":     {0: 0, 1:  0.20, 2:  0.50, 3:  0.70, 4:  0.60},  # peaks then plateaus
        "FASN":     {0: 0, 1:  0.15, 2:  0.30, 3:  0.20, 4: -0.10},  # peaks mid-stage (burnout)
        "SREBF1":   {0: 0, 1:  0.10, 2:  0.25, 3:  0.15, 4: -0.05},
        "NLRP3":    {0: 0, 1:  0.10, 2:  0.30, 3:  0.55, 4:  0.75},
        "DDIT3":    {0: 0, 1:  0.10, 2:  0.25, 3:  0.45, 4:  0.60},

        # Compensatory response then decline
        "HMOX1":    {0: 0, 1:  0.20, 2:  0.40, 3:  0.30, 4:  0.15},  # early defense then fades
        "NFE2L2":   {0: 0, 1:  0.10, 2:  0.20, 3:  0.10, 4: -0.10},  # Nrf2 peaks mid-disease
        "HSPA5":    {0: 0, 1:  0.15, 2:  0.30, 3:  0.40, 4:  0.45},  # BiP: ER stress response
        "FOXO1":    {0: 0, 1: -0.05, 2: -0.15, 3: -0.30, 4: -0.50},

        # mTOR: lipogenic drive increases early, complex late
        "MTOR":     {0: 0, 1:  0.10, 2:  0.20, 3:  0.15, 4:  0.05},
        "PRKAA1":   {0: 0, 1: -0.05, 2: -0.15, 3: -0.30, 4: -0.50},  # AMPK declines
        "TP53":     {0: 0, 1:  0.05, 2:  0.15, 3:  0.30, 4:  0.45},  # p53 accumulates

        # Immune/NF-κB
        "NFKB1":    {0: 0, 1:  0.10, 2:  0.25, 3:  0.40, 4:  0.50},
        "RELA":     {0: 0, 1:  0.10, 2:  0.30, 3:  0.45, 4:  0.55},
        "IKBKB":    {0: 0, 1:  0.10, 2:  0.25, 3:  0.35, 4:  0.40},

        # Fibrosis-specific
        "SMAD3":    {0: 0, 1:  0.10, 2:  0.30, 3:  0.60, 4:  1.00},
        "TGFBR1":   {0: 0, 1:  0.10, 2:  0.25, 3:  0.45, 4:  0.70},

        # Autophagy: initially up then exhausted
        "ULK1":     {0: 0, 1:  0.05, 2:  0.10, 3: -0.05, 4: -0.25},
        "BECN1":    {0: 0, 1:  0.05, 2:  0.10, 3: -0.05, 4: -0.20},

        # PCSK9
        "PCSK9":    {0: 0, 1:  0.10, 2:  0.15, 3:  0.05, 4: -0.15},
    }
    return trends.get(gene, None)


# ============================================================================
# PART D: EXPRESSION → PHASE WEIGHT CONVERSION
# ============================================================================

def compute_stage_fold_changes(expression_df, clinical_df, ern_genes):
    """
    Compute log2 fold-changes for ERN genes at each fibrosis stage vs. controls/F0.

    Parameters
    ----------
    expression_df : pd.DataFrame
        Genes × samples
    clinical_df : pd.DataFrame
        Must have 'sample_id' and 'fibrosis_stage' columns
    ern_genes : list
        Gene symbols to analyze

    Returns
    -------
    fc_df : pd.DataFrame
        Genes × stages, values are median log2FC
    """
    # Get baseline samples (CTRL or F0)
    baseline_samples = clinical_df[
        clinical_df["fibrosis_stage"].isin(["CTRL", "F0", "0"])
    ]["sample_id"].tolist()

    stages = ["F0", "F1", "F2", "F3", "F4"]
    # Also accept numeric strings
    stage_map = {"0": "F0", "1": "F1", "2": "F2", "3": "F3", "4": "F4",
                 "F0": "F0", "F1": "F1", "F2": "F2", "F3": "F3", "F4": "F4"}

    results = {}
    available_genes = [g for g in ern_genes if g in expression_df.index]
    missing_genes = [g for g in ern_genes if g not in expression_df.index]
    if missing_genes:
        print(f"  Warning: {len(missing_genes)} ERN genes not in expression data: {missing_genes[:5]}...")

    for stage in stages:
        # Get samples for this stage
        stage_samples = clinical_df[
            clinical_df["fibrosis_stage"].map(lambda x: stage_map.get(str(x), x)) == stage
        ]["sample_id"].tolist()

        stage_samples = [s for s in stage_samples if s in expression_df.columns]
        base_samples = [s for s in baseline_samples if s in expression_df.columns]

        if not stage_samples or not base_samples:
            continue

        fc_values = {}
        for gene in available_genes:
            stage_expr = expression_df.loc[gene, stage_samples].values.astype(float)
            base_expr = expression_df.loc[gene, base_samples].values.astype(float)

            # Pseudocount to avoid log(0)
            stage_mean = np.median(stage_expr) + 1
            base_mean = np.median(base_expr) + 1

            log2fc = np.log2(stage_mean / base_mean)
            fc_values[gene] = log2fc

        results[stage] = fc_values

    fc_df = pd.DataFrame(results)
    return fc_df


def fold_changes_to_gene_weights(fc_df, gene_annotations):
    """
    Convert per-gene fold-changes into expression-adjusted phase weights.

    Logic:
    - If a neg-entropy gene is downregulated (FC < 0): its neg-entropy
      contribution weakens → multiply neg categories by (1 + FC) where FC<0
    - If a pro-entropy gene is upregulated (FC > 0): its pro-entropy
      contribution strengthens → multiply pro categories by (1 + FC)
    - This gives a gene-level weight rather than a category-level weight

    Parameters
    ----------
    fc_df : pd.DataFrame
        Genes × stages, values are log2FC
    gene_annotations : dict

    Returns
    -------
    dict : stage -> {gene: {"pro_weight": float, "neg_weight": float}}
    """
    stage_weights = {}
    for stage in fc_df.columns:
        gene_weights = {}
        for gene in fc_df.index:
            fc = fc_df.loc[gene, stage]
            if np.isnan(fc):
                fc = 0

            # Convert log2FC to a multiplier
            # FC = 0 → weight = 1.0 (no change)
            # FC = +1 → weight = 2.0 (doubled expression)
            # FC = -1 → weight = 0.5 (halved expression)
            multiplier = 2 ** fc

            gene_weights[gene] = {
                "log2fc": fc,
                "multiplier": multiplier,
            }

        stage_weights[stage] = gene_weights

    return stage_weights


def compute_phase_vectors_expression_weighted(gene_annotations, gene_weights):
    """
    Compute phase vectors with expression-dependent asymmetric weighting.

    Key insight: when a gene is UPREGULATED in disease, its pro-entropy
    functions are typically the ones being activated (since disease =
    disorder accumulation). When DOWNREGULATED, its neg-entropy functions
    are the ones being lost.

    So for a dual-role gene like MTOR (metabolic_homeostasis + lipotoxicity):
      - Upregulated (FC > 0): lipotoxicity strengthens MORE than homeostasis
        → pro categories get multiplier, neg categories get 1/multiplier
      - Downregulated (FC < 0): homeostasis weakens MORE than lipotoxicity
        → neg categories get multiplier (<1), pro categories stay ~1

    For single-phase genes (pure neg or pure pro), the multiplier
    uniformly scales their contribution — their phase angle doesn't
    change (which is correct: SIRT3 downregulated is still neg-entropy,
    just weaker).

    The asymmetric shift only applies to genes with BOTH pro and neg
    categories, which is exactly where phase resolution matters.
    """
    phase_data = {}
    for gene, attrs in gene_annotations.items():
        pro_cats = [c for c in attrs["categories"] if ENTROPY_CATEGORIES[c]["sign"] == +1]
        neg_cats = [c for c in attrs["categories"] if ENTROPY_CATEGORIES[c]["sign"] == -1]
        is_dual = len(pro_cats) > 0 and len(neg_cats) > 0

        log2fc = 0.0
        multiplier = 1.0
        if gene in gene_weights:
            log2fc = gene_weights[gene]["log2fc"]
            multiplier = gene_weights[gene]["multiplier"]

        if is_dual and abs(log2fc) > 0.01:
            # Asymmetric weighting for dual-role genes
            # Upregulation (FC > 0) → pro-entropy functions dominate
            # Downregulation (FC < 0) → neg-entropy functions weaken
            #
            # We use a sigmoid-shaped asymmetry factor:
            #   pro_mult = multiplier^α    where α > 1 when FC > 0
            #   neg_mult = multiplier^(1/α)
            #
            # Simpler approach: shift based on FC direction
            # pro gets boosted by |FC|, neg gets dampened, or vice versa
            shift = abs(log2fc) * 0.5  # controls sensitivity

            if log2fc > 0:  # gene upregulated → pro-entropy dominates
                pro_mult = 1.0 + shift
                neg_mult = max(0.1, 1.0 - shift)
            else:  # gene downregulated → neg-entropy weakens
                pro_mult = max(0.1, 1.0 - shift * 0.5)
                neg_mult = max(0.1, 1.0 - shift)

            pro = len(pro_cats) * pro_mult
            neg = len(neg_cats) * neg_mult
        else:
            # Single-phase gene or no expression data:
            # uniform scaling (phase angle unchanged, magnitude changes)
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

        if abs(dominance) < 0.01:
            label = "balanced"
        elif abs(theta - np.pi/4) < 0.15:
            label = "phase_switchable"
        elif effective_sign == -1:
            label = "neg_entropy_dominant"
        else:
            label = "pro_entropy_dominant"

        phase_data[gene] = {
            "pro_score": round(pro, 4),
            "neg_score": round(neg, 4),
            "phase_angle": theta,
            "phase_angle_deg": np.degrees(theta),
            "phase_magnitude": magnitude,
            "phase_dominance": dominance,
            "effective_sign": effective_sign,
            "phase_label": label,
            "expression_multiplier": multiplier,
        }

    return phase_data


# ============================================================================
# PART E: STAGE-RESOLVED ERN ANALYSIS
# ============================================================================

def run_stage_analysis(gene_annotations, fc_df, stage_weights, output_dir):
    """
    Run the ERN pipeline independently for each fibrosis stage,
    using expression-weighted phase vectors.

    Returns a summary DataFrame comparing HGM rankings across stages.
    """
    from ern_pipeline_v2 import (build_demo_interactions, build_network,
                                  classify_entropy_edges_phased,
                                  compute_hub_metrics_phased)

    interactions = build_demo_interactions()
    all_results = {}

    for stage in fc_df.columns:
        print(f"\n  --- Stage {stage} ---")
        gw = stage_weights[stage]
        phase_data = compute_phase_vectors_expression_weighted(gene_annotations, gw)
        G = build_network(gene_annotations, interactions, phase_data)
        G = classify_entropy_edges_phased(G)
        df_metrics = compute_hub_metrics_phased(G)
        all_results[stage] = df_metrics

        # Print top 5
        print(f"  Top 5 HGMs at {stage}:")
        for _, row in df_metrics.head(5).iterrows():
            print(f"    {row['gene']:10s} ({row['full_name']:20s}) "
                  f"θ={row['phase_angle_deg']:5.1f}° "
                  f"lev={row['entropy_leverage']:6.1f} "
                  f"score={row['hgm_score']:.3f}")

    return all_results


def run_stage_analysis_standalone(gene_annotations, fc_df, stage_weights, output_dir):
    """
    Self-contained version that doesn't import from ern_pipeline_v2.
    Uses minimal network analysis for the stage comparison.
    """
    # Build interaction edges (simplified for standalone use)
    from ern_pipeline_v2 import build_demo_interactions
    interactions = build_demo_interactions()

    all_results = {}
    all_phase_data = {}

    for stage in fc_df.columns:
        gw = stage_weights.get(stage, {})
        phase_data = compute_phase_vectors_expression_weighted(gene_annotations, gw)
        all_phase_data[stage] = phase_data

        # Simple metrics: degree, phase properties
        stage_records = []
        for gene, pv in phase_data.items():
            stage_records.append({
                "gene": gene,
                "full_name": gene_annotations[gene]["name"],
                "stage": stage,
                "pro_score": pv["pro_score"],
                "neg_score": pv["neg_score"],
                "phase_angle_deg": pv["phase_angle_deg"],
                "phase_dominance": pv["phase_dominance"],
                "effective_sign": pv["effective_sign"],
                "phase_label": pv["phase_label"],
                "expression_multiplier": pv["expression_multiplier"],
                "log2fc": gw.get(gene, {}).get("log2fc", 0),
            })
        all_results[stage] = pd.DataFrame(stage_records)

    return all_results, all_phase_data


# ============================================================================
# PART F: VISUALIZATIONS
# ============================================================================

def plot_gene_trajectories(fc_df, gene_annotations, output_dir, genes_to_plot=None):
    """
    Plot expression trajectories (log2FC) across fibrosis stages for key genes.
    """
    if genes_to_plot is None:
        genes_to_plot = [
            # Neg-entropy (should decline)
            "SIRT3", "SIRT1", "PPARGC1A", "PPARA", "PRKAA1", "FOXO1",
            # Pro-entropy (should increase)
            "COL1A1", "TNF", "NLRP3", "RELA", "TGFB1", "FASN",
            # Dual-role / compensatory
            "HMOX1", "MTOR", "TP53", "NFE2L2",
        ]

    available = [g for g in genes_to_plot if g in fc_df.index]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    # Group genes by type
    groups = {
        "Neg-entropy (order-restoring)": [],
        "Pro-entropy (disorder)": [],
        "Dual-role / Compensatory": [],
        "Validated HGM candidates": [],
    }

    for gene in available:
        cats = gene_annotations[gene]["categories"]
        pro = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == +1)
        neg = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == -1)

        if gene in ["SIRT3", "SIRT1", "PRKAA1", "HMOX1", "FOXO1"]:
            groups["Validated HGM candidates"].append(gene)
        elif neg > pro:
            groups["Neg-entropy (order-restoring)"].append(gene)
        elif pro > neg:
            groups["Pro-entropy (disorder)"].append(gene)
        else:
            groups["Dual-role / Compensatory"].append(gene)

    stages = list(fc_df.columns)
    x = range(len(stages))
    colors_neg = plt.cm.Blues(np.linspace(0.4, 0.9, 8))
    colors_pro = plt.cm.Reds(np.linspace(0.4, 0.9, 8))
    colors_dual = plt.cm.Purples(np.linspace(0.4, 0.9, 8))
    colors_hgm = plt.cm.Greens(np.linspace(0.4, 0.9, 8))

    group_colors = {
        "Neg-entropy (order-restoring)": colors_neg,
        "Pro-entropy (disorder)": colors_pro,
        "Dual-role / Compensatory": colors_dual,
        "Validated HGM candidates": colors_hgm,
    }

    for ax_idx, (group_name, genes) in enumerate(groups.items()):
        if ax_idx >= len(axes):
            break
        ax = axes[ax_idx]
        colors = group_colors[group_name]

        for i, gene in enumerate(genes[:8]):  # max 8 per panel
            vals = fc_df.loc[gene, stages].values
            color = colors[i % len(colors)]
            ax.plot(x, vals, "o-", label=gene, color=color, linewidth=2, markersize=6)

        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(stages, fontsize=11)
        ax.set_ylabel("log₂ Fold Change vs F0", fontsize=11)
        ax.set_title(group_name, fontsize=13, fontweight="bold")
        ax.legend(fontsize=8, loc="best", ncol=2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Gene Expression Trajectories Across Fibrosis Stages",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "ern_gene_trajectories.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_dir / 'ern_gene_trajectories.png'}")


def plot_phase_trajectory(all_phase_data, gene_annotations, output_dir,
                          genes_to_track=None):
    """
    Show how phase angles change across fibrosis stages for key genes.
    This is the key validation plot: do dual-role genes actually cross
    the 45° phase boundary as disease progresses?
    """
    if genes_to_track is None:
        genes_to_track = ["SIRT3", "SIRT1", "HMOX1", "FOXO1", "PRKAA1",
                          "MTOR", "TP53", "NFKB1", "TGFB1", "NFE2L2",
                          "COL1A1", "RELA", "PPARGC1A"]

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

        # Color by initial phase
        initial_angle = angles[0] if not np.isnan(angles[0]) else 45
        if initial_angle > 60:
            color = "#1565C0"  # neg-entropy
        elif initial_angle < 30:
            color = "#C62828"  # pro-entropy
        else:
            color = "#7B1FA2"  # switchable

        ax.plot(range(len(stages)), angles, "o-", label=gene,
                color=color, linewidth=2, markersize=8)

        # Annotate endpoint
        ax.annotate(gene, (len(stages)-1, angles[-1]),
                    fontsize=8, fontweight="bold",
                    xytext=(8, 0), textcoords="offset points", va="center",
                    color=color)

    ax.axhline(45, color="gray", linestyle="--", alpha=0.5, linewidth=1)
    ax.axhspan(30, 60, alpha=0.05, color="purple")
    ax.text(0.02, 47, "Phase boundary (45°)", fontsize=9, color="gray",
            transform=ax.get_yaxis_transform())
    ax.text(0.02, 80, "NEG-ENTROPY DOMAIN", fontsize=10, color="#1565C0",
            alpha=0.4, transform=ax.get_yaxis_transform(), fontweight="bold")
    ax.text(0.02, 10, "PRO-ENTROPY DOMAIN", fontsize=10, color="#C62828",
            alpha=0.4, transform=ax.get_yaxis_transform(), fontweight="bold")

    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, fontsize=12)
    ax.set_xlabel("Fibrosis Stage", fontsize=13)
    ax.set_ylabel("Phase Angle θ (degrees)", fontsize=13)
    ax.set_title("Phase Angle Trajectories Across Disease Progression",
                 fontsize=15, fontweight="bold")
    ax.set_ylim(-5, 95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / "ern_phase_trajectories.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_dir / 'ern_phase_trajectories.png'}")


def plot_hgm_validation_heatmap(fc_df, gene_annotations, output_dir):
    """
    Heatmap: ERN genes × fibrosis stages, ordered by phase angle.
    Visual summary of the entropy landscape across disease.
    """
    import matplotlib.colors as mcolors

    # Order genes by their category (neg-entropy first, then dual, then pro)
    gene_order = []
    for gene in fc_df.index:
        if gene not in gene_annotations:
            continue
        cats = gene_annotations[gene]["categories"]
        pro = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == +1)
        neg = sum(1 for c in cats if ENTROPY_CATEGORIES[c]["sign"] == -1)
        gene_order.append((gene, neg - pro, gene_annotations[gene]["name"]))

    gene_order.sort(key=lambda x: -x[1])  # neg-entropy first
    genes_sorted = [g[0] for g in gene_order]
    labels_sorted = [f"{g[0]} ({g[2]})" for g in gene_order]

    data = fc_df.loc[genes_sorted].values

    fig, ax = plt.subplots(figsize=(10, max(16, len(genes_sorted) * 0.3)))
    cmap = plt.cm.RdBu_r
    norm = mcolors.TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=2.5)
    im = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(fc_df.columns)))
    ax.set_xticklabels(fc_df.columns, fontsize=11)
    ax.set_yticks(range(len(genes_sorted)))
    ax.set_yticklabels(labels_sorted, fontsize=7)
    ax.set_xlabel("Fibrosis Stage", fontsize=12)
    ax.set_title("Expression Changes Across Fibrosis\n(log₂FC vs F0, genes ordered by entropy class)",
                 fontsize=13, fontweight="bold")

    # Add dividing lines between entropy classes
    neg_count = sum(1 for g in gene_order if g[1] > 0)
    dual_count = sum(1 for g in gene_order if g[1] == 0)
    ax.axhline(neg_count - 0.5, color="black", linewidth=2)
    ax.axhline(neg_count + dual_count - 0.5, color="black", linewidth=2)

    ax.text(-0.7, neg_count / 2, "NEG", ha="right", va="center",
            fontsize=10, fontweight="bold", color="#1565C0")
    ax.text(-0.7, neg_count + dual_count / 2, "DUAL", ha="right", va="center",
            fontsize=10, fontweight="bold", color="#7B1FA2")
    ax.text(-0.7, neg_count + dual_count + (len(genes_sorted) - neg_count - dual_count) / 2,
            "PRO", ha="right", va="center", fontsize=10, fontweight="bold", color="#C62828")

    plt.colorbar(im, ax=ax, label="log₂ Fold Change", shrink=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "ern_expression_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_dir / 'ern_expression_heatmap.png'}")


# ============================================================================
# MAIN
# ============================================================================

def load_real_geo_data(geo_dir):
    """
    Load pre-downloaded GSE135251 data from download_gse135251.py output.
    Expects:
      geo_dir/count_matrix_ern_genes.csv  (genes × samples, gene symbols)
      geo_dir/clinical_metadata.csv       (sample metadata)
    """
    geo_dir = Path(geo_dir)

    # Load count matrix (ERN genes with gene symbols as index)
    count_path = geo_dir / "count_matrix_ern_genes.csv"
    if not count_path.exists():
        raise FileNotFoundError(
            f"Count matrix not found at {count_path}.\n"
            f"Run download_gse135251.py first:\n"
            f"  python download_gse135251.py --output {geo_dir}"
        )

    expression_df = pd.read_csv(count_path, index_col=0)
    print(f"  Loaded count matrix: {expression_df.shape[0]} genes × {expression_df.shape[1]} samples")

    # Load clinical metadata
    clinical_path = geo_dir / "clinical_metadata.csv"
    if not clinical_path.exists():
        raise FileNotFoundError(f"Clinical metadata not found at {clinical_path}")

    clinical_df = pd.read_csv(clinical_path)
    print(f"  Loaded clinical metadata: {len(clinical_df)} samples")

    # Standardize fibrosis stage labels
    # GSE135251 uses various formats: "0", "1", "F0", "F1", etc.
    def standardize_stage(s):
        s = str(s).strip()
        if s in ["0", "F0"]:
            return "F0"
        elif s in ["1", "F1"]:
            return "F1"
        elif s in ["2", "F2"]:
            return "F2"
        elif s in ["3", "F3"]:
            return "F3"
        elif s in ["4", "F4"]:
            return "F4"
        elif s.lower() in ["normal", "control", "healthy", "ctrl"]:
            return "CTRL"
        else:
            return s  # keep as-is

    clinical_df["fibrosis_stage"] = clinical_df["fibrosis_stage"].apply(standardize_stage)

    # Ensure sample IDs match between expression and clinical
    # The count matrix columns might be GSM IDs or other identifiers
    expr_samples = set(expression_df.columns)
    clin_samples = set(clinical_df["sample_id"])
    overlap = expr_samples & clin_samples

    if len(overlap) == 0:
        # Try matching by position or by GSM prefix in column names
        print(f"  Warning: No direct sample ID overlap. Attempting fuzzy matching...")
        # Check if expression columns contain GSM IDs
        gsm_map = {}
        for col in expression_df.columns:
            for _, row in clinical_df.iterrows():
                if row["sample_id"] in col or col in row["sample_id"]:
                    gsm_map[col] = row["sample_id"]
                    break
        if gsm_map:
            expression_df = expression_df.rename(columns=gsm_map)
            overlap = set(expression_df.columns) & clin_samples
            print(f"  Matched {len(overlap)} samples via fuzzy matching")

    if len(overlap) > 0:
        print(f"  {len(overlap)} samples with both expression + clinical data")
    else:
        print(f"  Warning: Could not match samples. Using all expression columns.")
        print(f"  Expression columns: {list(expression_df.columns)[:5]}...")
        print(f"  Clinical sample_ids: {list(clinical_df['sample_id'])[:5]}...")

    return expression_df, clinical_df


def main():
    parser = argparse.ArgumentParser(description="ERN–GEO Integration")
    parser.add_argument("--demo", action="store_true",
                        help="Use synthetic data (no internet needed)")
    parser.add_argument("--full", action="store_true",
                        help="Download GSE135251 from GEO (fallback to simulated)")
    parser.add_argument("--geo-dir", type=str, default=None,
                        help="Directory with pre-downloaded GSE135251 data "
                             "(from download_gse135251.py)")
    parser.add_argument("--output", type=str, default="ern_geo_results")
    parser.add_argument("--cache", type=str, default="geo_cache",
                        help="Cache directory for GEO downloads")
    args = parser.parse_args()

    # Determine mode
    if args.geo_dir:
        mode = "real"
    elif args.full:
        mode = "full"
    elif args.demo:
        mode = "demo"
    else:
        mode = "demo"

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  ERN–GEO Integration Module")
    if mode == "real":
        print(f"  Dataset: GSE135251 (REAL DATA from {args.geo_dir})")
    elif mode == "demo":
        print("  Dataset: Synthetic (based on published expression trends)")
    else:
        print("  Dataset: GSE135251 (downloading from GEO)")
    print("=" * 65)

    # Step 1: Load gene annotations
    print("\n[1/6] Loading ERN gene annotations...")
    gene_annotations = build_demo_gene_annotations()
    ern_genes = list(gene_annotations.keys())
    print(f"  {len(ern_genes)} ERN genes")

    # Step 2: Get expression data
    print("\n[2/6] Loading expression data...")
    if mode == "real":
        expression_df, clinical_df = load_real_geo_data(args.geo_dir)
    elif mode == "full":
        expression_df, clinical_df = download_gse135251(args.cache)
        if expression_df is None:
            print("  GEOparse could not extract expression data.")
            print("  Please run download_gse135251.py first, then use --geo-dir.")
            print("  Falling back to simulated data for now.")
            expression_df, clinical_df = generate_synthetic_expression(gene_annotations)
    else:
        print("  Generating synthetic expression data (based on published trends)...")
        expression_df, clinical_df = generate_synthetic_expression(gene_annotations)

    print(f"  Expression: {expression_df.shape[0]} genes × {expression_df.shape[1]} samples")
    print(f"  Clinical: {len(clinical_df)} samples")
    print(f"  Fibrosis stages: {clinical_df['fibrosis_stage'].value_counts().to_dict()}")

    # Step 3: Compute fold changes
    print("\n[3/6] Computing stage-wise fold changes...")
    fc_df = compute_stage_fold_changes(expression_df, clinical_df, ern_genes)
    print(f"  Fold-change matrix: {fc_df.shape[0]} genes × {fc_df.shape[1]} stages")
    fc_df.to_csv(output_dir / "stage_fold_changes.csv")
    print(f"  Saved: {output_dir / 'stage_fold_changes.csv'}")

    # Show key genes
    key_genes = ["SIRT3", "SIRT1", "PRKAA1", "HMOX1", "FOXO1",
                 "COL1A1", "TNF", "MTOR", "TP53", "TGFB1"]
    key_available = [g for g in key_genes if g in fc_df.index]
    print(f"\n  Key gene fold-changes (log2FC vs F0):")
    print(fc_df.loc[key_available].round(3).to_string())

    # Step 4: Convert to phase weights
    print("\n[4/6] Computing expression-weighted phase vectors per stage...")
    stage_weights = fold_changes_to_gene_weights(fc_df, gene_annotations)

    # Compute phase data per stage
    all_phase_data = {}
    for stage in fc_df.columns:
        gw = stage_weights[stage]
        phase_data = compute_phase_vectors_expression_weighted(gene_annotations, gw)
        all_phase_data[stage] = phase_data

    # Print phase shifts for dual-role genes
    dual_genes = ["MTOR", "TP53", "NFKB1", "TGFB1", "HMGCR", "STAT3"]
    print(f"\n  Phase angle shifts for dual-role genes:")
    header = f"  {'Gene':10s}" + "".join(f"  {s:>8s}" for s in fc_df.columns)
    print(header)
    for gene in dual_genes:
        if gene not in gene_annotations:
            continue
        angles = []
        for stage in fc_df.columns:
            if gene in all_phase_data[stage]:
                angles.append(f"{all_phase_data[stage][gene]['phase_angle_deg']:8.1f}")
            else:
                angles.append(f"{'N/A':>8s}")
        print(f"  {gene:10s}" + "".join(f"  {a}" for a in angles))

    # Step 5: Visualize
    print("\n[5/6] Generating visualizations...")
    plot_gene_trajectories(fc_df, gene_annotations, output_dir)
    plot_phase_trajectory(all_phase_data, gene_annotations, output_dir)
    plot_hgm_validation_heatmap(fc_df, gene_annotations, output_dir)

    # Step 6: Export combined results
    print("\n[6/6] Exporting results...")

    # Combined phase table across stages
    records = []
    for stage in fc_df.columns:
        for gene, pv in all_phase_data[stage].items():
            records.append({
                "gene": gene,
                "full_name": gene_annotations[gene]["name"],
                "stage": stage,
                "log2fc": fc_df.loc[gene, stage] if gene in fc_df.index else 0,
                "expression_multiplier": pv["expression_multiplier"],
                "pro_score": pv["pro_score"],
                "neg_score": pv["neg_score"],
                "phase_angle_deg": round(pv["phase_angle_deg"], 2),
                "phase_dominance": round(pv["phase_dominance"], 3),
                "effective_sign": pv["effective_sign"],
                "phase_label": pv["phase_label"],
            })
    combined_df = pd.DataFrame(records)
    combined_df.to_csv(output_dir / "stage_phase_vectors.csv", index=False)
    print(f"  Saved: {output_dir / 'stage_phase_vectors.csv'}")

    # Summary
    summary = {
        "n_genes": len(ern_genes),
        "n_samples": len(clinical_df),
        "stages": list(fc_df.columns),
        "n_genes_with_expression": int(fc_df.shape[0]),
        "dual_role_genes": dual_genes,
        "phase_shifts": {
            gene: {
                stage: round(all_phase_data[stage][gene]["phase_angle_deg"], 2)
                for stage in fc_df.columns if gene in all_phase_data[stage]
            }
            for gene in dual_genes if gene in gene_annotations
        },
    }
    with open(output_dir / "integration_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved: {output_dir / 'integration_summary.json'}")

    print("\n" + "=" * 65)
    print("  Integration complete!")
    print(f"  Results in: {output_dir}/")
    print("\n  Next steps:")
    print("  1. Run with --full to use real GSE135251 data")
    print("  2. Feed stage_phase_vectors.csv back into ern_pipeline_v2.py")
    print("  3. Compare HGM rankings across stages")
    print("  4. Validate on GSE130970 or GSE126848")
    print("=" * 65)


if __name__ == "__main__":
    main()
