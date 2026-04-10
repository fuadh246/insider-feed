#!/usr/bin/env python3
"""Rebuild core Postgres tables from local parquet files.

Usage examples:
    python -m scripts.rebuild_databases --dry-run
    python -m scripts.rebuild_databases --if-exists replace
    python -m scripts.rebuild_databases --only form4_trades filing_table
    python -m scripts.rebuild_databases --include-features
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from typing import Literal

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from utils.db import get_postgres_engine


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TableSpec:
    table: str
    source: Path
    transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None


def normalize_sp500_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {
        "Symbol": "symbol",
        "Security": "security",
        "GICS Sector": "gics_sector",
        "GICS Sub-Industry": "gics_sub_industry",
        "Headquarters Location": "headquarters_location",
        "Date added": "date_added",
        "CIK": "cik",
        "Founded": "founded",
    }
    out = df.rename(columns=col_map).copy()
    if "date_added" in out.columns:
        out["date_added"] = pd.to_datetime(out["date_added"], errors="coerce")
    return out


def build_filing_table_from_ready(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "filed_date": pd.to_datetime(df["filing_date"], errors="coerce").dt.date,
            "issuer_name": df.get("issuername"),
            "issuer_cik": pd.Series([pd.NA] * len(df), dtype="Int64"),
            "issuer_symbol": df.get("issuertradingsymbol"),
            "owner_cik": pd.to_numeric(df.get("rptownercik"), errors="coerce"),
            "owner_name": df.get("rptownername"),
            "security_title": df.get("security_title"),
            "transaction_date": pd.to_datetime(df.get("trans_date"), errors="coerce").dt.date,
            "transaction_code": df.get("trans_code"),
            "transaction_shares": pd.to_numeric(df.get("trans_shares"), errors="coerce"),
            "transaction_price_per_share": pd.to_numeric(df.get("trans_pricepershare"), errors="coerce"),
            "shares_after_transaction": pd.to_numeric(df.get("shrs_ownd_folwng_trans"), errors="coerce"),
        }
    )

    # accession_number is not numeric CIK; keep issuer_cik null where conversion fails.
    out = out.dropna(subset=["issuer_symbol", "transaction_date"], how="any")
    return out


def find_latest_features_file(temp_dir: Path) -> Path | None:
    candidates = sorted(temp_dir.glob("insider_features_*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def get_table_specs(include_features: bool) -> list[TableSpec]:
    downloads = PROJECT_ROOT / "data" / "downloads"
    prices = PROJECT_ROOT / "data" / "prices"
    temp = PROJECT_ROOT / "data" / "temp"

    specs: list[TableSpec] = [
        TableSpec(
            table="form4_trades",
            source=downloads / "form4cleaned_data.parquet",
        ),
        TableSpec(
            table="ready_for_feature_engineering",
            source=downloads / "ready_for_feature_engineering.parquet",
        ),
        TableSpec(
            table="filing_table",
            source=downloads / "ready_for_feature_engineering.parquet",
            transform=build_filing_table_from_ready,
        ),
        TableSpec(
            table="stock_prices",
            source=prices / "stock_prices.parquet",
        ),
        TableSpec(
            table="sp500_constituents",
            source=downloads / "sp500.parquet",
            transform=normalize_sp500_columns,
        ),
    ]

    if include_features:
        latest_features = find_latest_features_file(temp)
        if latest_features:
            specs.append(TableSpec(table="insider_features", source=latest_features))

    return specs


def parse_only(values: list[str] | None) -> set[str]:
    if not values:
        return set()
    return {v.strip().lower() for v in values if v.strip()}


def load_parquet(source: Path) -> pd.DataFrame:
    return pd.read_parquet(source)


def add_serial_id_if_missing(engine: Engine, table: str) -> None:
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS id SERIAL PRIMARY KEY"))


def to_table_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", value.strip()).lower()


def should_run(table: str, only_set: set[str]) -> bool:
    return not only_set or table.lower() in only_set


def rebuild_tables(
    engine: Engine,
    specs: list[TableSpec],
    if_exists: Literal["replace", "append"],
    only_set: set[str],
    dry_run: bool,
) -> None:
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dry run: {dry_run}")
    print(f"if_exists strategy: {if_exists}")

    for spec in specs:
        table = to_table_name(spec.table)
        if not should_run(table, only_set):
            continue

        if not spec.source.exists():
            print(f"SKIP {table}: source missing -> {spec.source}")
            continue

        df = load_parquet(spec.source)
        if spec.transform:
            df = spec.transform(df)

        print(f"LOAD {table}: {len(df):,} rows x {len(df.columns)} cols from {spec.source}")

        if dry_run:
            continue

        # Avoid duplicate id columns when rebuilding filing_table from parquet.
        if table == "filing_table" and if_exists == "replace":
            df.to_sql(table, engine, if_exists=if_exists, index=False)
            add_serial_id_if_missing(engine, table)
        else:
            df.to_sql(table, engine, if_exists=if_exists, index=False)

        with engine.begin() as conn:
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
            print(f"DONE {table}: {count:,} rows in database")


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild Postgres tables from local parquet assets")
    parser.add_argument(
        "--if-exists",
        choices=["replace", "append"],
        default="replace",
        help="pandas to_sql if_exists strategy (default: replace)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        help="Optional table filter, e.g. --only form4_trades filing_table",
    )
    parser.add_argument(
        "--include-features",
        action="store_true",
        help="Also load latest data/temp/insider_features_*.parquet into insider_features",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be loaded without writing to Postgres",
    )
    args = parser.parse_args()

    specs = get_table_specs(include_features=args.include_features)
    only_set = parse_only(args.only)

    engine = get_postgres_engine()
    try:
        rebuild_tables(
            engine=engine,
            specs=specs,
            if_exists=args.if_exists,
            only_set=only_set,
            dry_run=args.dry_run,
        )
    finally:
        engine.dispose()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



