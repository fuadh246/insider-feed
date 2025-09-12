#!/usr/bin/env python3
"""
extract_form4.py

Scan a folder containing SEC Insider Transactions flat files (tab-delimited UTF-8),
find Form 4 submissions and their NONDERIV_TRANS / DERIV_TRANS records, join with
REPORTINGOWNER and SUBMISSION metadata, and export a combined CSV or write to PostgreSQL.

Usage:
    python extract_form4.py /path/to/folder --out csv --csv /tmp/form4_all.csv
    python extract_form4.py /path/to/folder --out pg  # write to Postgres

Options:
    --include-derivatives    Also include DERIV_TRANS rows (default: True)
    --limit N                Only keep first N rows (for quick tests)
"""

from pathlib import Path
import argparse
import pandas as pd
import sys
import re
from utils.db import get_postgres_engine, get_superbase_postgres_engine
from utils.custom_logging import get_logger
logger = get_logger("extract_form4_Q")


DATE_FORMAT = "%d-%b-%Y"

def find_file(folder: Path, base_name_patterns):
    for pat in base_name_patterns:
        files = list(folder.glob(f"{pat}*"))
        if files:
            files_sorted = sorted(files, key=lambda p: p.name.lower())
            return files_sorted[0]
        files = [p for p in folder.iterdir() if p.name.lower().startswith(pat.lower())]
        if files:
            return sorted(files, key=lambda p: p.name.lower())[0]
    return None

def read_tab_file(path: Path, parse_dates=None):
    if path is None or not path.exists():
        return None
    try:
        df = pd.read_csv(path, sep="\t", dtype=str, encoding="utf-8", low_memory=False)
    except Exception:
        df = pd.read_csv(path, sep="\t", dtype=str, encoding="utf-8", engine="python")
    df.columns = [c.strip() for c in df.columns]
    if parse_dates:
        for col in parse_dates:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], format=DATE_FORMAT, errors="coerce")
    return df

def is_form4(doc_val: str):
    if pd.isna(doc_val):
        return False
    s = str(doc_val).strip().upper()
    if re.search(r'\bFORM\s*4\b', s):
        return True
    if re.fullmatch(r'4(/A)?', s):
        return True
    if re.fullmatch(r'4A', s):
        return True
    if re.fullmatch(r'4-A', s):
        return True
    return False

def main():
    parser = argparse.ArgumentParser(description="Extract Form 4 transactions from SEC Insider Transactions files.")
    parser.add_argument("folder", type=str, help="Folder path containing SEC Insider Transaction .txt files")
    parser.add_argument("--out", choices=["csv", "pg", "both"], default="csv", help="Output format")
    parser.add_argument("--csv", type=str, help="CSV output path")
    parser.add_argument("--include-derivatives", action="store_true", help="Include DERIV_TRANS rows",default='True')
    parser.add_argument("--limit", type=int, default=None, help="Limit rows (for testing)")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists() or not folder.is_dir():
        logger.info("Folder does not exist or is not a directory:", folder, file=sys.stderr)
        sys.exit(2)

    submission_file = find_file(folder, ["SUBMISSION"])
    reportingowner_file = find_file(folder, ["REPORTINGOWNER"])
    nonderiv_trans_file = find_file(folder, ["NONDERIV_TRANS", "NONDERIV-TRANS"])
    deriv_trans_file = find_file(folder, ["DERIV_TRANS", "DERIV-TRANS"])

    if submission_file is None:
        logger.info("Could not find SUBMISSION file in the folder.", file=sys.stderr)
        sys.exit(2)

    logger.info(f"Reading SUBMISSION from: {submission_file}")
    submissions = read_tab_file(submission_file, parse_dates=["FILING_DATE", "PERIOD_OF_REPORT", "DATE_OF_ORIG_SUB"])
    submissions.columns = [c.upper() for c in submissions.columns]

    submissions["IS_FORM4"] = submissions.get("DOCUMENT_TYPE", "").apply(lambda v: is_form4(v))
    form4_submissions = submissions[submissions["IS_FORM4"]].copy()
    logger.info(f"Found {len(form4_submissions)} Form 4 submissions.")

    reportingowners = None
    if reportingowner_file and reportingowner_file.exists():
        logger.info(f"Reading REPORTINGOWNER from: {reportingowner_file}")
        reportingowners = read_tab_file(reportingowner_file)
        reportingowners.columns = [c.upper() for c in reportingowners.columns]

    nonderiv = pd.DataFrame()
    if nonderiv_trans_file and nonderiv_trans_file.exists():
        logger.info(f"Reading NONDERIV_TRANS from: {nonderiv_trans_file}")
        nonderiv = read_tab_file(nonderiv_trans_file, parse_dates=["TRANS_DATE", "DEEMED_EXECUTION_DATE"])
        nonderiv.columns = [c.upper() for c in nonderiv.columns]
        nonderiv = nonderiv[nonderiv["ACCESSION_NUMBER"].isin(form4_submissions["ACCESSION_NUMBER"])]
        logger.info(f"Found {len(nonderiv)} NONDERIV_TRANS rows for Form 4.")

    deriv = pd.DataFrame()
    if args.include_derivatives and deriv_trans_file and deriv_trans_file.exists():
        logger.info(f"Reading DERIV_TRANS from: {deriv_trans_file}")
        deriv = read_tab_file(deriv_trans_file, parse_dates=["TRANS_DATE", "DEEMED_EXECUTION_DATE", "EXCERCISE_DATE", "EXPIRATION_DATE"])
        deriv.columns = [c.upper() for c in deriv.columns]
        deriv = deriv[deriv["ACCESSION_NUMBER"].isin(form4_submissions["ACCESSION_NUMBER"])]
        logger.info(f"Found {len(deriv)} DERIV_TRANS rows for Form 4.")

    # --- Merge transactions ---
    rows = []
    if not nonderiv.empty:
        merged_nd = nonderiv.merge(form4_submissions.drop(columns=["IS_FORM4"], errors="ignore"),
                                   on="ACCESSION_NUMBER", how="left")
        if reportingowners is not None and "ACCESSION_NUMBER" in reportingowners.columns:
            merged_nd = merged_nd.merge(reportingowners, on="ACCESSION_NUMBER", how="left", suffixes=("", "_OWNER"))
        merged_nd["TXN_KIND"] = "NONDERIV"
        rows.append(merged_nd)

    if args.include_derivatives and not deriv.empty:
        merged_d = deriv.merge(form4_submissions.drop(columns=["IS_FORM4"], errors="ignore"),
                               on="ACCESSION_NUMBER", how="left")
        if reportingowners is not None and "ACCESSION_NUMBER" in reportingowners.columns:
            merged_d = merged_d.merge(reportingowners, on="ACCESSION_NUMBER", how="left", suffixes=("", "_OWNER"))
        merged_d["TXN_KIND"] = "DERIV"
        rows.append(merged_d)

    combined = pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()

    # normalize numeric columns
    for col in ["TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_TOTAL_VALUE",
                "SHRS_OWND_FOLWNG_TRANS", "VALU_OWND_FOLWNG_TRANS"]:
        if col in combined.columns:
            combined[col] = pd.to_numeric(combined[col], errors="coerce")

    if "TRANS_DATE" in combined.columns:
        combined["TRANS_DATE"] = pd.to_datetime(combined["TRANS_DATE"], errors="coerce", format=DATE_FORMAT)

    prefer_cols = [
        "ACCESSION_NUMBER", "ISSUERTRADINGSYMBOL", "ISSUERNAME", "FILING_DATE", "PERIOD_OF_REPORT",
        "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP",
        "TXN_KIND", "NONDERIV_TRANS_SK", "DERIV_TRANS_SK",
        "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE", "TRANS_ACQUIRED_DISP_CD",
        "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_TOTAL_VALUE",
        "SHRS_OWND_FOLWNG_TRANS", "VALU_OWND_FOLWNG_TRANS", "DIRECT_INDIRECT_OWNERSHIP"
    ]
    present_pref = [c for c in prefer_cols if c in combined.columns]
    combined = combined[present_pref]

    if args.limit:
        combined = combined.head(args.limit)

    # --- Output ---
    if args.out in ("csv", "both"):
        csv_path = args.csv or "form4_combined.csv"
        combined.to_csv(csv_path, index=False, encoding="utf-8")
        logger.info(f"Wrote combined CSV to: {csv_path}")

    if args.out in ("pg", "both"):
        engine = get_postgres_engine()
        combined.to_sql(
            "form4_trades",
            engine,
            if_exists="append",
            index=False,
            method="multi"
        )
    #     sb_engine = get_superbase_postgres_engine()
    #     combined.to_sql(
    #         "form4_trades",
    #         sb_engine,
    #         if_exists="replace",
    #         index=False,
    #         method="multi"
    #     )
    #     logger.info("Wrote combined table to PostgreSQL DB (table: form4_trades)")

    logger.info("Done. Rows in output: %s", len(combined))


if __name__ == "__main__":
    main()
