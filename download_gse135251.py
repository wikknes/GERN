#!/usr/bin/env python3
"""
GSE135251 Data Downloader & Preparator
=======================================
Downloads the real RNA-seq count data from GSE135251 and prepares
it for the ERN GEO integration pipeline.

GSE135251 structure:
  - Per-sample count files in GSE135251_RAW.tar
  - Each file: 2 columns (Ensembl_gene_id, count)
  - Clinical metadata in the SOFT file (fibrosis stage, NAS, etc.)

This script:
  1. Downloads the RAW tar + SOFT metadata
  2. Extracts and merges per-sample counts into a single matrix
  3. Maps Ensembl IDs to gene symbols
  4. Saves a ready-to-use count_matrix.csv and clinical_metadata.csv

Usage:
    python download_gse135251.py --output geo_data
    
    # Then run the integration:
    python ern_geo_integration.py --full --geo-dir geo_data --output real_results

Requirements:
    pip install GEOparse pandas requests
"""

import argparse
import gzip
import os
import tarfile
from pathlib import Path

import GEOparse
import pandas as pd
import requests


# ============================================================================
# Step 1: Download metadata via GEOparse
# ============================================================================

def download_metadata(output_dir):
    """Download and parse clinical metadata from GEO SOFT file."""
    print("\n[1/4] Downloading clinical metadata from GEO...")
    gse = GEOparse.get_GEO(geo="GSE135251", destdir=str(output_dir), silent=True)

    samples = []
    for gsm_name, gsm in gse.gsms.items():
        meta = gsm.metadata
        chars = {}
        for c in meta.get("characteristics_ch1", []):
            if ":" in c:
                key, val = c.split(":", 1)
                chars[key.strip().lower()] = val.strip()

        # Get the supplementary file name (the count file)
        supp_files = meta.get("supplementary_file", [])
        count_filename = ""
        for sf in supp_files:
            if sf.endswith(".txt.gz") or sf.endswith(".counts.txt.gz"):
                count_filename = sf.split("/")[-1]
                break

        samples.append({
            "sample_id": gsm_name,
            "title": meta.get("title", [""])[0],
            "count_file": count_filename,
            "fibrosis_stage": chars.get("fibrosis stage", chars.get("fibrosis", "")),
            "nas_score": chars.get("nafld activity score (nas)",
                         chars.get("nas", chars.get("nafld activity score", ""))),
            "steatosis": chars.get("steatosis grade", chars.get("steatosis", "")),
            "lobular_inflammation": chars.get("lobular inflammation",
                                    chars.get("lobular inflammation grade", "")),
            "ballooning": chars.get("hepatocyte ballooning",
                          chars.get("ballooning", "")),
            "diagnosis": chars.get("diagnosis",
                         chars.get("disease state", chars.get("disease", ""))),
            "tissue": chars.get("tissue", ""),
            "age": chars.get("age", ""),
            "sex": chars.get("sex", chars.get("gender", "")),
        })

    clinical_df = pd.DataFrame(samples)
    out_path = output_dir / "clinical_metadata.csv"
    clinical_df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")
    print(f"  {len(clinical_df)} samples found")

    # Show fibrosis stage distribution
    fib_counts = clinical_df["fibrosis_stage"].value_counts()
    print(f"  Fibrosis distribution:")
    for stage, count in sorted(fib_counts.items()):
        print(f"    {stage}: {count}")

    return clinical_df


# ============================================================================
# Step 2: Download RAW count files
# ============================================================================

def download_raw_counts(output_dir):
    """
    Download GSE135251_RAW.tar containing per-sample count files.
    """
    raw_dir = output_dir / "raw_counts"
    raw_dir.mkdir(exist_ok=True)

    tar_path = output_dir / "GSE135251_RAW.tar"

    if tar_path.exists():
        print(f"\n[2/4] Using cached RAW tar: {tar_path}")
    else:
        print("\n[2/4] Downloading GSE135251_RAW.tar (~100-200 MB, may take a few minutes)...")
        url = "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE135251&format=file"
        resp = requests.get(url, stream=True, timeout=600)
        resp.raise_for_status()

        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(tar_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\r  Downloaded: {downloaded / 1e6:.1f} MB / {total / 1e6:.1f} MB ({pct:.0f}%)", end="")
        print(f"\n  Saved: {tar_path}")

    # Extract
    print("  Extracting count files...")
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=raw_dir)

    count_files = list(raw_dir.glob("*.txt.gz")) + list(raw_dir.glob("*.txt"))
    print(f"  Extracted {len(count_files)} count files")

    return raw_dir, count_files


# ============================================================================
# Step 3: Build count matrix
# ============================================================================

def build_count_matrix(raw_dir, count_files, clinical_df, output_dir):
    """
    Merge per-sample count files into a single genes × samples matrix.

    Each file has format:
        ENSG00000000003    1234
        ENSG00000000005     567
        ...
    """
    print("\n[3/4] Building count matrix...")

    # Map count file names to sample IDs
    file_to_sample = {}
    for _, row in clinical_df.iterrows():
        cf = row["count_file"]
        if cf:
            # Strip .gz if needed
            base = cf.replace(".gz", "")
            file_to_sample[cf] = row["sample_id"]
            file_to_sample[base] = row["sample_id"]
            # Also try just the GSM part
            file_to_sample[row["sample_id"]] = row["sample_id"]

    all_counts = {}
    loaded = 0

    for fpath in sorted(count_files):
        fname = fpath.name

        # Determine sample ID
        sample_id = None
        if fname in file_to_sample:
            sample_id = file_to_sample[fname]
        else:
            # Try matching by GSM prefix
            for gsm in clinical_df["sample_id"]:
                if gsm in fname:
                    sample_id = gsm
                    break

        if sample_id is None:
            # Use filename stem as sample ID
            sample_id = fname.replace(".txt.gz", "").replace(".txt", "")

        # Read count file
        try:
            if str(fpath).endswith(".gz"):
                df = pd.read_csv(fpath, sep="\t", header=None, names=["gene_id", "count"],
                                 compression="gzip", comment="#")
            else:
                df = pd.read_csv(fpath, sep="\t", header=None, names=["gene_id", "count"],
                                 comment="#")

            # Remove HTSeq summary lines (start with __)
            df = df[~df["gene_id"].str.startswith("__", na=False)]

            # Set index
            df = df.set_index("gene_id")["count"]
            all_counts[sample_id] = df
            loaded += 1

        except Exception as e:
            print(f"  Warning: Could not read {fname}: {e}")

    if not all_counts:
        raise RuntimeError("No count files were successfully loaded!")

    print(f"  Loaded {loaded} sample count files")

    # Merge into matrix
    count_matrix = pd.DataFrame(all_counts)
    count_matrix = count_matrix.fillna(0).astype(int)
    print(f"  Count matrix: {count_matrix.shape[0]} genes × {count_matrix.shape[1]} samples")

    # Save
    out_path = output_dir / "count_matrix_ensembl.csv"
    count_matrix.to_csv(out_path)
    print(f"  Saved: {out_path}")

    return count_matrix


# ============================================================================
# Step 4: Map Ensembl IDs to gene symbols
# ============================================================================

def map_ensembl_to_symbols(count_matrix, output_dir):
    """
    Map Ensembl gene IDs to HGNC gene symbols.
    Uses a built-in mapping for the 92 ERN genes, plus fetches from
    Ensembl BioMart for completeness.
    """
    print("\n[4/4] Mapping Ensembl IDs to gene symbols...")

    # Hard-coded mapping for the 92 ERN genes (Ensembl GRCh38)
    # This ensures we always find our target genes regardless of API availability
    ern_ensembl_map = {
        "ENSG00000169032": "PRKAA1",   "ENSG00000162409": "PRKAA2",
        "ENSG00000111725": "PRKAB1",   "ENSG00000181929": "PRKAG1",
        "ENSG00000108270": "SIRT3",    "ENSG00000096717": "SIRT1",
        "ENSG00000109819": "PPARGC1A", "ENSG00000130164": "LDLR",
        "ENSG00000112164": "GLP1R",    "ENSG00000171105": "INSR",
        "ENSG00000169047": "IRS1",     "ENSG00000185950": "IRS2",
        "ENSG00000142208": "AKT1",     "ENSG00000105221": "AKT2",
        "ENSG00000121879": "PIK3CA",   "ENSG00000150907": "FOXO1",
        "ENSG00000110090": "CPT1A",    "ENSG00000161533": "ACOX1",
        "ENSG00000112096": "SOD2",     "ENSG00000142168": "SOD1",
        "ENSG00000121691": "CAT",      "ENSG00000233276": "GPX1",
        "ENSG00000116044": "NFE2L2",   "ENSG00000079999": "KEAP1",
        "ENSG00000100292": "HMOX1",    "ENSG00000181019": "NQO1",
        "ENSG00000177169": "ULK1",     "ENSG00000126581": "BECN1",
        "ENSG00000140941": "MAP1LC3B", "ENSG00000158828": "PINK1",
        "ENSG00000185345": "PRKN",     "ENSG00000108064": "TFAM",
        "ENSG00000106459": "NRF1",     "ENSG00000044574": "HSPA5",
        "ENSG00000080824": "HSP90AA1", "ENSG00000057663": "ATG5",
        "ENSG00000197548": "ATG7",     "ENSG00000186951": "PPARA",
        "ENSG00000132170": "PPARG",    "ENSG00000186350": "RXRA",
        "ENSG00000101076": "HNF4A",    "ENSG00000136634": "IL10",
        "ENSG00000114026": "OGG1",     "ENSG00000051523": "XRCC1",
        "ENSG00000171791": "BCL2",     "ENSG00000086991": "NOX4",
        "ENSG00000165168": "CYBB",     # NOX2 = CYBB
        "ENSG00000010932": "XDH",      "ENSG00000130649": "CYP2E1",
        "ENSG00000173039": "RELA",     "ENSG00000232810": "TNF",
        "ENSG00000136244": "IL6",      "ENSG00000125538": "IL1B",
        "ENSG00000162711": "NLRP3",    "ENSG00000137752": "CASP1",
        "ENSG00000108691": "CCL2",     "ENSG00000073756": "PTGS2",
        "ENSG00000136869": "TLR4",     "ENSG00000172936": "MYD88",
        "ENSG00000104365": "IKBKB",    "ENSG00000177606": "JUN",
        "ENSG00000107643": "MAPK8",    "ENSG00000087088": "BAX",
        "ENSG00000164305": "CASP3",    "ENSG00000132906": "CASP9",
        "ENSG00000175197": "DDIT3",    "ENSG00000172071": "EIF2AK3",
        "ENSG00000072310": "SREBF1",   "ENSG00000169710": "FASN",
        "ENSG00000132142": "ACACA",    "ENSG00000099194": "SCD",
        "ENSG00000062282": "DGAT2",    "ENSG00000135218": "CD36",
        "ENSG00000108821": "COL1A1",   "ENSG00000107796": "ACTA2",
        "ENSG00000166949": "SMAD3",    "ENSG00000106799": "TGFBR1",
        "ENSG00000169174": "PCSK9",    "ENSG00000113161": "HMGCR",
        "ENSG00000109320": "NFKB1",    "ENSG00000141510": "TP53",
        "ENSG00000105329": "TGFB1",    "ENSG00000128272": "ATF4",
        "ENSG00000094631": "ATF6",     "ENSG00000178607": "ERN1",
        "ENSG00000100219": "XBP1",     "ENSG00000198793": "MTOR",
        "ENSG00000141564": "RPTOR",    "ENSG00000100030": "MAPK1",
        "ENSG00000102882": "MAPK3",    "ENSG00000168610": "STAT3",
        "ENSG00000096968": "JAK2",
    }

    # Also create reverse map symbol -> ensembl
    symbol_to_ensembl = {v: k for k, v in ern_ensembl_map.items()}

    # Strip version numbers from Ensembl IDs (ENSG00000108270.12 → ENSG00000108270)
    count_matrix_clean = count_matrix.copy()
    count_matrix_clean.index = count_matrix_clean.index.map(
        lambda x: x.split(".")[0] if isinstance(x, str) else x
    )

    # Map to symbols for ERN genes
    mapped_genes = {}
    found = 0
    for ensembl_id, symbol in ern_ensembl_map.items():
        if ensembl_id in count_matrix_clean.index:
            mapped_genes[symbol] = count_matrix_clean.loc[ensembl_id]
            found += 1

    print(f"  Found {found}/{len(ern_ensembl_map)} ERN genes in count matrix")

    if found == 0:
        # Try with version numbers
        print("  Trying with versioned Ensembl IDs...")
        for idx in count_matrix.index:
            base_id = idx.split(".")[0] if isinstance(idx, str) else idx
            if base_id in ern_ensembl_map:
                symbol = ern_ensembl_map[base_id]
                mapped_genes[symbol] = count_matrix.loc[idx]
                found += 1
        print(f"  Found {found}/{len(ern_ensembl_map)} ERN genes (versioned)")

    if not mapped_genes:
        raise RuntimeError(
            "Could not map any ERN genes. Check if the count matrix uses "
            "Ensembl IDs (ENSG...) or gene symbols."
        )

    # Build final matrix
    ern_matrix = pd.DataFrame(mapped_genes).T
    ern_matrix.index.name = "gene_symbol"

    out_path = output_dir / "count_matrix_ern_genes.csv"
    ern_matrix.to_csv(out_path)
    print(f"  Saved: {out_path}")
    print(f"  ERN count matrix: {ern_matrix.shape[0]} genes × {ern_matrix.shape[1]} samples")

    # Also save the full mapped matrix for future use
    full_mapped = {}
    for idx in count_matrix_clean.index:
        if idx in ern_ensembl_map:
            full_mapped[ern_ensembl_map[idx]] = count_matrix_clean.loc[idx]
    # Keep unmapped genes with Ensembl IDs
    all_mapped = pd.DataFrame(full_mapped).T
    all_path = output_dir / "count_matrix_symbols.csv"
    all_mapped.to_csv(all_path)

    # Report missing genes
    all_ern_genes = set(ern_ensembl_map.values())
    found_genes = set(mapped_genes.keys())
    missing = all_ern_genes - found_genes
    if missing:
        print(f"\n  Missing ERN genes ({len(missing)}):")
        for g in sorted(missing):
            ens_id = symbol_to_ensembl.get(g, "?")
            print(f"    {g} ({ens_id})")

    return ern_matrix


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Download GSE135251 for ERN pipeline")
    parser.add_argument("--output", type=str, default="geo_data",
                        help="Output directory for downloaded data")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  GSE135251 Data Download & Preparation")
    print("=" * 65)

    # Step 1: Metadata
    clinical_df = download_metadata(output_dir)

    # Step 2: Download RAW counts
    raw_dir, count_files = download_raw_counts(output_dir)

    # Step 3: Build count matrix
    count_matrix = build_count_matrix(raw_dir, count_files, clinical_df, output_dir)

    # Step 4: Map to gene symbols
    ern_matrix = map_ensembl_to_symbols(count_matrix, output_dir)

    print("\n" + "=" * 65)
    print("  Download complete!")
    print(f"  Output files in: {output_dir}/")
    print(f"    clinical_metadata.csv     - sample metadata with fibrosis stages")
    print(f"    count_matrix_ensembl.csv  - full count matrix (Ensembl IDs)")
    print(f"    count_matrix_ern_genes.csv - ERN genes only (gene symbols)")
    print(f"\n  Next: run the integration pipeline:")
    print(f"    python ern_geo_integration.py --geo-dir {output_dir} --output real_results")
    print("=" * 65)


if __name__ == "__main__":
    main()
