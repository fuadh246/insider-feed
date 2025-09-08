"""
Usage Examples for filling_table CLI

This file shows how to use the CLI tool (cli.py) with different commands.

Run commands from the terminal like this:
    python -m cli.cli <command> [options]
"""

EXAMPLES = [
    {
        "description": "List the latest 10 records",
        "command": "python -m cli.cli list --limit 10"
    },
    {
        "description": "Filter by filed date",
        "command": "python -m cli.cli filter --filed_date 2025-08-29"
    },
    {
        "description": "Filter by issuer name (partial match)",
        "command": "python -m cli.cli filter --issuer Microsoft"
    },
    {
        "description": "Filter by stock symbol",
        "command": "python -m cli.cli filter --symbol AAPL --limit 5"
    },
    {
        "description": "Filter by date range",
        "command": "python -m cli.cli filter --after 2024-01-01 --before 2024-06-01"
    },
    {
        "description": "Filter by transaction type (Buy = P, Sell = S)",
        "command": "python -m cli.cli filter --code P --limit 15"
    },
    {
        "description": "Get a single record by ID",
        "command": "python -m cli.cli get 42"
    },
    {
        "description": "Show total number of filed date dates in the table.",
        "command": "python -m cli.cli dates --count"
    },
    {
        "description": "Show number of unique filed date dates in the table",
        "command": "python -m cli.cli dates --days"
    },
    {
        "description": "Show the most recent filed date in filling table",
        "command": "python -m cli.cli dates --last_date"
    },
    {
        "description": "Show the earliest filed date in filling table",
        "command": "python -m cli.cli dates --first_date"
    },
    {
        "description": "Export data to CSV",
        "command": "python -m cli.cli export --filename insider.csv --limit 200"
    }
]


def show_examples():
    print("\n=== CLI Usage Examples ===\n")
    for ex in EXAMPLES:
        print(f"▶ {ex['description']}")
        print(f"   $ {ex['command']}\n")


if __name__ == "__main__":
    show_examples()
