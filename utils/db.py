import os
from dotenv import load_dotenv
import urllib.parse

load_dotenv()
from sqlalchemy import create_engine, text

def get_postgres_engine():
    user = os.getenv("POSTGRES_USER", "")
    password = os.getenv("POSTGRES_PASSWORD", "")
    db = os.getenv("POSTGRES_DB", "stock")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")

    db_url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
    return create_engine(db_url)

def get_superbase_postgres_engine():
    user = os.getenv("SB_USER")
    password = urllib.parse.quote_plus(os.getenv("SB_PASSWORD"))
    db = os.getenv("SB_DBNAME")
    host = os.getenv("SB_HOST")
    port = os.getenv("SB_PORT", "5432")

    missing = []
    if not user:
        missing.append("SB_USER")
    if not password:
        missing.append("SB_PASSWORD")
    if not db:
        missing.append("SB_DBNAME")
    if not host:
        missing.append("SB_HOST")
    if missing:
        raise ValueError(f"Missing required environment variables for Supabase Postgres: {', '.join(missing)}")

    db_url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
    # For debugging, print the connection string with password masked
    return create_engine(db_url)


# aws access

if __name__ == "__main__":
    engine = get_postgres_engine()
    with engine.connect() as conn:
        result = conn.execute(text("SELECT version();"))
        print(result.fetchone())

    try:
        sb_engine = get_superbase_postgres_engine()
        with sb_engine.connect() as conn:
            result = conn.execute(text("SELECT version();"))
            print(result.fetchone())
    except Exception as e:
        print(f"[ERROR] {e}")
