import pytest
from sqlalchemy import text
from utils.db import get_postgres_engine, get_superbase_postgres_engine

def test_postgres_connection():
    engine = get_postgres_engine()
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1;"))
            value = result.scalar()
            assert value == 1, "Database did not return expected result"
    except Exception as e:
        pytest.fail(f"Database connection failed: {e}")

def test_current_database():
    engine = get_postgres_engine()
    with engine.connect() as conn:
        dbname = conn.execute(text("SELECT current_database();")).scalar()
        assert dbname == "stock"

def test_superbase_postgres_connection():
    engine = get_superbase_postgres_engine()
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1;"))
            value = result.scalar()
            assert value == 1, "Database did not return expected result"
    except Exception as e:
        pytest.fail(f"Database connection failed: {e}")

def test_superbase_current_database():
    engine = get_superbase_postgres_engine()
    with engine.connect() as conn:
        dbname = conn.execute(text("SELECT current_database();")).scalar()
        assert dbname == "postgres"

