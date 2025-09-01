import click
import pandas as pd
from sqlalchemy import text
from rich.console import Console
from rich.table import Table
from utils.db import get_postgres_engine as db
engine = db()
console = Console()

def run_query(query, params=None):
    with engine.begin() as conn:
        result = conn.execute(text(query), params or {})
        df = pd.DataFrame(result.fetchall(), columns=result.keys())
    return df


def print_table(df: pd.DataFrame, title="Results"):
    if df.empty:
        console.print("[red]No results found[/red]")
        return

    table = Table(title=title)

    # Add headers
    for col in df.columns:
        table.add_column(str(col), overflow="fold")

    # Add rows
    for _, row in df.iterrows():
        table.add_row(*[str(x) if x is not None else "" for x in row.tolist()])

    console.print(table)


#  CLI Setup
@click.group()
def cli():
    """CLI tool for querying the filling_table."""
    pass

@cli.command()
@click.option("--limit", default=10, help="Number of rows to show (default=10).")
def list(limit):
    """List records from filling_table."""
    query = "SELECT * FROM filling_table ORDER BY id DESC LIMIT :limit"
    df = run_query(query, {"limit": limit})
    print_table(df, title=f"Latest {limit} Records")


# ---- Filter ----
@cli.command()
@click.option("--filed_date", help="Filter by filed_date (YYYY-MM-DD).")
@click.option("--issuer", help="Filter by issuer_name (partial match).")
@click.option("--symbol", help="Filter by issuer_symbol (exact match).")
@click.option("--after", help="Filter by transaction_date after YYYY-MM-DD.")
@click.option("--before", help="Filter by transaction_date before YYYY-MM-DD.")
@click.option("--code", help="Filter by transaction_code.")
@click.option("--limit", default=20, help="Number of rows to show.")
def filter(filed_date, issuer, symbol, after, before, code, limit):
    """Filter records in filling_table with conditions."""
    query = "SELECT * FROM filling_table WHERE 1=1"
    params = {}

    if filed_date:
        query += " AND filed_date = :filed_date"
        params["filed_date"] = filed_date

    if issuer:
        query += " AND issuer_name ILIKE :issuer"
        params["issuer"] = f"%{issuer}%"
    if symbol:
        query += " AND issuer_symbol = :symbol"
        params["symbol"] = symbol
    if after:
        query += " AND transaction_date >= :after"
        params["after"] = after
    if before:
        query += " AND transaction_date <= :before"
        params["before"] = before
    if code:
        query += " AND transaction_code = :code"
        params["code"] = code

    query += " ORDER BY transaction_date DESC LIMIT :limit"
    params["limit"] = limit

    df = run_query(query, params)
    print_table(df, title="Filtered Results")


#  Show One Record
@cli.command()
@click.argument("id", type=int)
def get(id):
    """Get a single record by ID."""
    query = "SELECT * FROM filling_table WHERE id = :id"
    df = run_query(query, {"id": id})
    print_table(df, title=f"Record ID {id}")


#  Export
@cli.command()
@click.option("--filename", default="export.csv", help="Filename to save results.")
@click.option("--limit", default=100, help="Number of rows to export.")
def export(filename, limit):
    """Export filling_table data to CSV."""
    query = "SELECT * FROM filling_table ORDER BY id DESC LIMIT :limit"
    df = run_query(query, {"limit": limit})
    df.to_csv(filename, index=False)
    console.print(f"[green]✅ Exported {len(df)} rows to {filename}[/green]")


if __name__ == "__main__":
    cli()
