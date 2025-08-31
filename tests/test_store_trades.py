import unittest
import pandas as pd
import logging
from sqlalchemy import text
from utils.db import get_postgres_engine as db
from scripts.fetch_data import store_trades_to_db

class StoreTradesTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Create database engine and define test table name."""
        cls.engine = db()
        cls.test_table = "filling_table_test"

        # Create a simple logger for testing
        cls.logger = logging.getLogger("test_logger")
        cls.logger.setLevel(logging.INFO)
        if not cls.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            cls.logger.addHandler(handler)

    def setUp(self):
        """Clean up test table before each test."""
        with self.engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {self.test_table};"))

    def tearDown(self):
        """Clean up test table after each test."""
        with self.engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {self.test_table};"))

    def test_store_trades_to_db(self):
        """Test storing trades into a temporary table."""
        # Create sample DataFrame
        sample_trades_df = pd.DataFrame([
            {
                "issuer_name": "Apple Inc.",
                "issuer_cik": 320193,
                "issuer_symbol": "AAPL",
                "owner_cik": 1234567,
                "owner_name": "Tim Cook",
                "security_title": "Common Stock",
                "transaction_date": "2025-08-29",
                "transaction_code": "P",
                "transaction_shares": 1000,
                "transaction_price_per_share": 180.50,
                "shares_after_transaction": 5000
            },
            {
                "issuer_name": "Microsoft Corp.",
                "issuer_cik": 789019,
                "issuer_symbol": "MSFT",
                "owner_cik": 7654321,
                "owner_name": "Satya Nadella",
                "security_title": "Common Stock",
                "transaction_date": "2025-08-28",
                "transaction_code": "S",
                "transaction_shares": 500,
                "transaction_price_per_share": 330.75,
                "shares_after_transaction": 1500
            }
        ])

        # Call function with logger
        store_trades_to_db(
            sample_trades_df,
            logger=self.logger,
            table_name=self.test_table,
            if_exists="replace"
        )

        # Verify row count in DB
        with self.engine.connect() as conn:
            count = conn.execute(text(f"SELECT COUNT(*) FROM {self.test_table};")).scalar()
            self.assertEqual(count, len(sample_trades_df), f"Expected {len(sample_trades_df)} rows, found {count}")


if __name__ == '__main__':
    unittest.main()
