import os
import requests
import pandas as pd
from dotenv import load_dotenv
from pathlib import Path
load_dotenv()
BASE_PATH = Path(os.getcwd())
DATA_TEMP_DIR = BASE_PATH / "data" / "temp"

HEADERS = {
    "User-Agent": os.getenv("USER_AGENT")
}
print(HEADERS)

def extract_table_from_idx(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    # use the --- line
    sep_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith('----'):
            sep_idx = i
            break

    if sep_idx is None:
        raise ValueError("Separator line not found")

    # start after separator
    data_lines = lines[sep_idx+1:]

    rows = []
    data = pd.DataFrame()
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
    # filter form 4
    data = data[data['form_type']=="4"]
    return data



def get_form_feed_daily_and_extract_form4(date_str: str) -> None: 
    """
    Downloads the daily feed from the url
    Args:
    date_str: Date string in YYYYMMDD format('20250807').
    """
    year = int(date_str[:4])
    month = int(date_str[4:6])
    qtr = (month - 1) // 3 + 1

    url = f"https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{qtr}/form.{date_str}.idx"
    print(f"Downloading from {url} ...")
    
    DATA_TEMP_DIR.mkdir(parents=True, exist_ok=True)

    try:
        response = requests.get(url, headers=HEADERS)
        response.raise_for_status()
        file_path = DATA_TEMP_DIR / f"{date_str}_daily_index.idx"
        file_path.write_bytes(response.content)
        print(f"File downloaded and saved to {file_path}")
        form4s = extract_table_from_idx(file_path)
        print(f"Parsed {len(form4s)} records from idx file.")
        file_path.unlink()
        print(f"Temp file: {file_path} has been deleted after successfuly getting the data.")
        return form4s
    except requests.HTTPError as e:
        print(f"Failed to get the file {url}, HTTP error: {e}")
    except Exception as e:
        print(f"Unexpected error occurred: {e}")


def main():
    # gets all the form4 file links
    form4s = get_form_feed_daily_and_extract_form4("20250807")
    form4s

if __name__ == "__main__":
    main()
