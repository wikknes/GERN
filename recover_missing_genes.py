#!/usr/bin/env python3
"""
recover_missing_genes.py
========================
Diagnoses and fixes the three missing ERN genes (SIRT3, NOX2/CYBB, ACACA)
from the GSE135251 raw count data.

Run this AFTER download_gse135251.py, BEFORE ern_geo_integration.py.

Usage:
    python recover_missing_genes.py --geo-dir geo_data

What it does:
  1. Scans count_matrix_ensembl.csv for the Ensembl IDs of missing genes
  2. Tries versioned IDs (ENSG00000108270.14, etc.)
  3. Fixes the NOX2 → CYBB symbol mismatch
  4. Outputs an updated count_matrix_ern_genes.csv with all 92 genes
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

# The three missing genes and their Ensembl IDs
MISSING_GENES = {
    "SIRT3": {
        "ensembl": "ENSG00000108270",
        "aliases": ["SIRT3"],
        "note": "Paper's top HGM candidate, BBR primary target",
    },
    "ACACA": {
        "ensembl": "ENSG00000132142",
        "aliases": ["ACACA", "ACC1", "ACAC"],
        "note": "ACC1 — malonyl-CoA production, lipogenesis",
    },
    "NOX2": {
        "ensembl": "ENSG00000165168",
        # NOX2 is a common name, but official HGNC symbol is CYBB
        "aliases": ["CYBB", "NOX2", "CGD"],
        "note": "NADPH oxidase 2, official symbol CYBB",
    },
}


def scan_ensembl_matrix(geo_dir):
    """Scan the full Ensembl count matrix for missing genes."""
    ensembl_path = Path(geo_dir) / "count_matrix_ensembl.csv"

    if not ensembl_path.exists():
        print(f"  ERROR: {ensembl_path} not found.")
        print(f"  Run download_gse135251.py --output {geo_dir} first.")
        sys.exit(1)

    print(f"  Loading {ensembl_path}...")
    # Read just the index to save memory
    full_matrix = pd.read_csv(ensembl_path, index_col=0)
    all_ids = set(full_matrix.index)
    print(f"  Full matrix: {len(all_ids)} Ensembl IDs × {full_matrix.shape[1]} samples")

    # Show some example IDs to understand format
    sample_ids = list(all_ids)[:5]
    print(f"  Example Ensembl IDs: {sample_ids}")
    has_version = any("." in str(x) for x in sample_ids)
    print(f"  IDs have version suffix: {has_version}")

    found = {}
    not_found = {}

    for gene_name, info in MISSING_GENES.items():
        base_id = info["ensembl"]

        # Try exact match
        if base_id in all_ids:
            print(f"\n  ✓ {gene_name} ({base_id}): FOUND (exact match)")
            found[gene_name] = full_matrix.loc[base_id]
            continue

        # Try with version suffixes
        versioned = [x for x in all_ids if str(x).startswith(base_id + ".")]
        if versioned:
            vid = versioned[0]  # take first version
            print(f"\n  ✓ {gene_name} ({base_id}): FOUND as {vid} (versioned)")
            found[gene_name] = full_matrix.loc[vid]
            continue

        # Try partial match
        partial = [x for x in all_ids if base_id in str(x)]
        if partial:
            pid = partial[0]
            print(f"\n  ✓ {gene_name} ({base_id}): FOUND as {pid} (partial match)")
            found[gene_name] = full_matrix.loc[pid]
            continue

        # Not found at all
        print(f"\n  ✗ {gene_name} ({base_id}): NOT FOUND in Ensembl matrix")
        print(f"    This gene may have been filtered during original QC")
        print(f"    (low expression / insufficient reads)")
        not_found[gene_name] = info

    return found, not_found, full_matrix


def update_ern_matrix(geo_dir, found_genes):
    """Add recovered genes to the ERN count matrix."""
    ern_path = Path(geo_dir) / "count_matrix_ern_genes.csv"

    if not ern_path.exists():
        print(f"  ERROR: {ern_path} not found.")
        sys.exit(1)

    ern_matrix = pd.read_csv(ern_path, index_col=0)
    print(f"\n  Current ERN matrix: {ern_matrix.shape[0]} genes × {ern_matrix.shape[1]} samples")

    # Also fix CYBB → NOX2 if CYBB is present but NOX2 isn't
    if "CYBB" in ern_matrix.index and "NOX2" not in ern_matrix.index:
        ern_matrix = ern_matrix.rename(index={"CYBB": "NOX2"})
        print("  Fixed: CYBB renamed to NOX2")

    # Add recovered genes
    added = 0
    for gene_name, gene_data in found_genes.items():
        if gene_name not in ern_matrix.index:
            # Align columns
            common_cols = ern_matrix.columns.intersection(gene_data.index)
            if len(common_cols) > 0:
                ern_matrix.loc[gene_name] = gene_data[common_cols]
                added += 1
                print(f"  Added: {gene_name} ({len(common_cols)} samples)")
            else:
                print(f"  WARNING: {gene_name} found but sample IDs don't match")
        else:
            print(f"  {gene_name} already present in ERN matrix")

    # Save updated matrix
    backup_path = Path(geo_dir) / "count_matrix_ern_genes.backup.csv"
    pd.read_csv(ern_path, index_col=0).to_csv(backup_path)
    print(f"\n  Backup saved: {backup_path}")

    ern_matrix.to_csv(ern_path)
    print(f"  Updated ERN matrix: {ern_matrix.shape[0]} genes × {ern_matrix.shape[1]} samples")
    print(f"  Saved: {ern_path}")
    print(f"  Genes added: {added}")

    return ern_matrix


def main():
    parser = argparse.ArgumentParser(description="Recover missing ERN genes from GSE135251")
    parser.add_argument("--geo-dir", type=str, required=True,
                        help="Directory with GSE135251 data (from download_gse135251.py)")
    args = parser.parse_args()

    print("=" * 65)
    print("  Recovering Missing ERN Genes")
    print("=" * 65)

    # Scan for missing genes
    print("\n[1/2] Scanning Ensembl count matrix for missing genes...")
    found, not_found, full_matrix = scan_ensembl_matrix(args.geo_dir)

    # Report
    print(f"\n  Found: {len(found)} / {len(MISSING_GENES)}")
    if not_found:
        print(f"  Still missing: {list(not_found.keys())}")
        for gene, info in not_found.items():
            print(f"    {gene}: {info['note']}")
            print(f"    You may need to check if this gene is expressed in liver tissue")
            print(f"    or use an alternative dataset that includes it.")

    # Update the ERN matrix
    if found:
        print(f"\n[2/2] Updating ERN count matrix...")
        ern_matrix = update_ern_matrix(args.geo_dir, found)
    else:
        print(f"\n[2/2] No genes to add.")

    print("\n" + "=" * 65)
    print("  Recovery complete!")
    print(f"  Now re-run: python ern_geo_integration.py --geo-dir {args.geo_dir} --output real_results")
    print("=" * 65)


if __name__ == "__main__":
    main()
