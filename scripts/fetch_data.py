import argparse
import os
import time
import random
import requests
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from cli.sms import send_sms
from dotenv import load_dotenv
import xml.etree.ElementTree as ET
from utils.db import get_postgres_engine  as db , get_superbase_postgres_engine as db_sup
from utils.custom_logging import get_logger

load_dotenv()

BASE_PATH = Path(os.getcwd()).parent
DATA_TEMP_DIR = BASE_PATH / "data" / "temp"
DATA_TRADE_DIR = BASE_PATH / "data" / "trades_data"
LOG_FILE = BASE_PATH / "logs"

MAX_RETRIES = 5
SLEEP_BETWEEN_CALLS = 0.3 

HEADERS = {
    "User-Agent": os.getenv("USER_AGENT")
}

# Use global logger
logger = get_logger("form4_scraper")
db_logger = get_logger("db_logger")

def extract_table_from_idx(file_path):

    """Extracts the tabel from daily feed. Daily feed comes as .idx file. I'm using lines to strip out the table and filter thr form 4 links.
    """
    logger.info(f"Extracting data from idx file: {file_path}")
    with open(file_path, 'r') as f:
        lines = f.readlines()
    # use the --- line
    sep_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith('----'):
            sep_idx = i
            break

    if sep_idx is None:
        logger.error("Separator line not found in idx file")
        raise ValueError("Separator line not found")

    # start after separator
    data_lines = lines[sep_idx+1:]

    rows = []
    for line in data_lines:
        if line.strip() == '':
            continue  
        
        form_type = line[0:17].strip()
        company_name = line[18:79].strip()
        cik = line[80:91].strip()
        date_filed = line[92:100].strip()
        file_name = line[100:].strip()

        rows.append({
            'form_type': form_type,
            'company_name': company_name,
            'cik': cik,
            'date_filed': date_filed,
            'file_name': file_name
        })
    data = pd.DataFrame(rows)
    data = data[data['form_type']=="4"]
    logger.info(f"Extracted {len(data)} form 4 records from idx file")
    return data

def get_form_feed_daily_and_extract_form4(date_str: str):
    """
    downloads the daily feed from the system. gets the file and removes the temp .idx file after success.
    df of extracted from the file metadata, or None if failed.
    """
    year = int(date_str[:4])
    month = int(date_str[4:6])
    qtr = (month - 1) // 3 + 1

    url = f"https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{qtr}/form.{date_str}.idx"
    logger.info(f"Downloading daily index file from {url}")

    DATA_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    file_path = DATA_TEMP_DIR / f"{date_str}_daily_index.idx"
    max_retries = 5
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, headers=HEADERS, timeout=15)
            
            if response.status_code == 429:
                wait_time = 2 ** attempt + random.uniform(0, 1)
                logger.warning(f"Status: 429 - Rate limit hit. Sleeping {wait_time:.2f}s before retry {attempt}/{max_retries}...")
                time.sleep(wait_time)
                continue
            
            response.raise_for_status()
            file_path.write_bytes(response.content)
            logger.info(f"File downloaded and saved to {file_path}")
            form4s = extract_table_from_idx(file_path)
            logger.info(f"Parsed {len(form4s)} Form 4 records.") 
            file_path.unlink()
            logger.info(f"Temp file deleted: {file_path}")

            return form4s
        
        except requests.RequestException as e:
            wait_time = 2 ** attempt + random.uniform(0, 1)
            logger.error(f"Attempt {attempt}/{max_retries} failed: {e}")
            logger.info(f"Retrying in {wait_time:.2f}s...")
            time.sleep(wait_time)

    logger.critical("All retries failed. Returning None.")
    return None

def process_form4_trades(form4s, date):
    """
    Processes each Form 4 entry, fetches trade data, and returns a list of DataFrames.
    """
    trades_list = []
    for _, trade in tqdm(form4s.iterrows(), total=len(form4s), desc="Processing Form 4s"):
        file_name = trade['file_name']
        try:
            row_df = fetch_form4_to_df(file_name, date)
            if not row_df.empty:
                trades_list.append(row_df)
            # else:
            #     logger.warning(f"Empty DataFrame returned for file {file_name} on date {date}. This may indicate a parsing issue.")
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                logger.warning("Hit SEC rate limit, sleeping for 5 seconds...")
                time.sleep(5)
                continue
            logger.error(f"HTTP error during fetch_form4_to_df: {e}")
            continue
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            continue
        time.sleep(0.25)
    return trades_list

def fetch_form4_to_df(file_path, date):
    url = f"https://www.sec.gov/Archives/{file_path}"
    logger.debug(f"Getting form 4 from {url}")
    try:
        response = requests.get(url, headers=HEADERS)
        response.raise_for_status()
    except requests.HTTPError as e:
        logger.error(f"http error {e.response.status_code} getting {url}")
        raise

    content = response.text

    # <ownershipDocument> block
    start_tag = "<ownershipDocument>"
    end_tag = "</ownershipDocument>"
    start_idx = content.find(start_tag)
    end_idx = content.find(end_tag, start_idx)
    if start_idx == -1 or end_idx == -1:
        logger.error("ownershipDocument section not found in the fetched content")
    xml_str = content[start_idx:end_idx + len(end_tag)]

    root = ET.fromstring(xml_str)

    # issuer 
    issuer = root.find("issuer")
    issuer_name = issuer.findtext("issuerName")
    issuer_cik = issuer.findtext("issuerCik")
    issuer_symbol = issuer.findtext("issuerTradingSymbol")

    # owner 
    reporting_owner = root.find("reportingOwner")
    owner_id = reporting_owner.find("reportingOwnerId")
    owner_cik = owner_id.findtext("rptOwnerCik")
    owner_name = owner_id.findtext("rptOwnerName")

    #transactions
    rows = []
    nd_table = root.find("nonDerivativeTable")
    if nd_table is not None:
        for nd_trans in nd_table.findall("nonDerivativeTransaction"):
            # Extract and sanitize transaction_date
            raw_date = nd_trans.findtext("transactionDate/value")
            if raw_date:
                transaction_date = raw_date[:10]  # Keep only YYYY-MM-DD
            else:
                transaction_date = None
            row = {
                "filed_date": pd.to_datetime(date),
                "issuer_name": issuer_name,
                "issuer_cik": issuer_cik,
                "issuer_symbol": issuer_symbol,
                "owner_cik": owner_cik,
                "owner_name": owner_name,
                "security_title": nd_trans.findtext("securityTitle/value"),
                "transaction_date": transaction_date,
                "transaction_code": nd_trans.findtext("transactionCoding/transactionCode"),
                "transaction_shares": nd_trans.findtext("transactionAmounts/transactionShares/value"),
                "transaction_price_per_share": nd_trans.findtext("transactionAmounts/transactionPricePerShare/value"),
                "shares_after_transaction": nd_trans.findtext("postTransactionAmounts/sharesOwnedFollowingTransaction/value"),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def store_trades_to_db(trades_df, table_name="filing_table", if_exists="append"):
    try:
        if table_name == "daily_filing_table":
            engine = db_sup()
        else:
            engine = db()
        trades_df.to_sql(table_name, engine, if_exists=if_exists, index=False)
        engine.dispose()
        logger.info(f"Stored {len(trades_df)} records to database table {table_name}")
        db_logger.info(f"Saved to superbase and postgres local")
        logger.info("Database connection closed.")
        return True
    except Exception as e:
        logger.error(f"Failed to store trades to DB: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Form 4 Scraper')
    parser.add_argument('--date', type=str, help='Date in YYYYMMDD format')
    args = parser.parse_args()
    if not args.date:
        logger.error("Date argument is required. Use --date YYYYMMDD")
        return
    date = args.date
    logger.info(f"Starting Form 4 scraper for {date}")
    db_logger.info(f"DB logger started for {date}")

    form4s = get_form_feed_daily_and_extract_form4(date)
    if form4s is None:
        logger.error("No form 4 data found.")
        send_sms('Error', f"No Form 4 data found for {date}", caller="form4_scraper")
        return
    form4s.to_csv(os.path.join(DATA_TEMP_DIR,f"form4s_{date}.csv"))
    logger.info(f"Saved raw form 4 index data to form4s_{date}.csv")
    trades_list = process_form4_trades(form4s, date)
    trades = pd.concat(trades_list, ignore_index=True)
    stored = store_trades_to_db(trades, table_name="filing_table", if_exists="append")
    stored_sb = store_trades_to_db(trades, table_name="daily_filing_table", if_exists="append")
    if stored and stored_sb:
        db_logger.info("Trades data stored successfully in both databases.")
    else:
        output_path = os.path.join(DATA_TRADE_DIR, f"{date}_trades.csv")
        trades.to_csv(output_path, index=False)
        logger.info(f"Saved trades data to {output_path} due to DB storage failure.")
    # Cleanup: remove form4s_{date}.csv from temp folder
    temp_form4s_path = os.path.join(DATA_TEMP_DIR, f"form4s_{date}.csv")

    try:
        if os.path.exists(temp_form4s_path):
            os.remove(temp_form4s_path)
            logger.info(f"Removed temp file: {temp_form4s_path}")
    except Exception as e:
        logger.warning(f"Failed to remove temp file {temp_form4s_path}: {e}")

    send_sms(
        "Alert",
        f"Form 4 Scraper Summary for {pd.to_datetime(date)}:\n"
        f"Form 4s found: {len(form4s) if form4s is not None else 0}\n"
        f"Trades extracted: {len(trades) if 'trades' in locals() else 0}\n"
        f"DB stored: {'Yes' if stored else 'No'}\n"
        f"File: {'Stored on file' if not stored else 'DB'}",
        caller="form4_scraper"
    )
    logger.info("Form 4 scraper finished successfully.")



if __name__ == "__main__":
    main()

# usage
# python -m scripts.fetch_data --date 20230915