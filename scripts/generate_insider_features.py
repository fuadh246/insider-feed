"""
This script processes the entire insider trading dataset and generates
rolling window features for all stocks. The output is saved as a parquet file.
The script will:
1. Load data
2. Process all symbols in the dataset
3. Calculate rolling window features (30, 60, 90 days)
4. Takes forever to run (many hours) need to run parallel or on a server
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from typing import List
from dotenv import load_dotenv
from datetime import datetime, timedelta
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.db import get_postgres_engine

def flush_print(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()

warnings.filterwarnings("ignore")

def load_data_from_db():
    """Load insider trading data from local PostgreSQL database."""
    load_dotenv()
    engine = get_postgres_engine()
    query = """
        SELECT issuer_symbol AS issuertradingsymbol,
               issuer_name AS issuername,
               owner_cik AS rptownercik,
               owner_name AS rptownername,
               transaction_date AS trans_date,
               transaction_code AS trans_code,
               transaction_shares AS trans_shares,
               transaction_price_per_share AS trans_pricepershare,
               transaction_shares * transaction_price_per_share AS trans_total_value,
               shares_after_transaction AS shrs_ownd_folwng_trans,
               CASE
                   WHEN transaction_code = 'P' THEN 'Buy'
                   WHEN transaction_code = 'S' THEN 'Sell'
                   ELSE transaction_code
               END AS trans_category
        FROM filing_table
        WHERE issuer_symbol IS NOT NULL
          AND transaction_date IS NOT NULL
    """
    df = pd.read_sql(query, engine)
    engine.dispose()
    flush_print(f"Loaded {len(df):,} rows with {len(df.columns)} columns from PostgreSQL")
    return df

def calculate_insider_features_batch(df: pd.DataFrame, 
                                   symbols: List[str], 
                                   windows: List[int] = [30, 60, 90],
                                   batch_name: str = "") -> pd.DataFrame:
    """
    Calc trading features for a batch of symbols.
    
    Parameters:
        DataFrame with insider trading data
        List of symbols to process
        Rolling window periods in days
        Name for this batch (for logging)
    """
    batch_start_time = time.time()
    
    print(f"Loading data for {len(symbols)} symbols...")
    batch_df = df[df['issuertradingsymbol'].isin(symbols)].copy()
    batch_df = batch_df.dropna(subset=['trans_date', 'issuertradingsymbol', 'rptownercik'])
    batch_df['trans_date'] = pd.to_datetime(batch_df['trans_date'])
    batch_df['trans_shares'] = batch_df['trans_shares'].fillna(0)
    batch_df['trans_pricepershare'] = batch_df['trans_pricepershare'].fillna(0)
    batch_df['trans_total_value'] = batch_df['trans_total_value'].fillna(0)
    batch_df['shrs_ownd_folwng_trans'] = batch_df['shrs_ownd_folwng_trans'].fillna(0)
    batch_df['is_buy'] = batch_df['trans_category'] == 'Buy'
    batch_df['is_sell'] = batch_df['trans_category'] == 'Sell'
    batch_df['buy_amount'] = np.where(batch_df['is_buy'], batch_df['trans_total_value'], 0)
    batch_df['sell_amount'] = np.where(batch_df['is_sell'], batch_df['trans_total_value'], 0)
    batch_df['buy_shares'] = np.where(batch_df['is_buy'], batch_df['trans_shares'], 0)
    batch_df['sell_shares'] = np.where(batch_df['is_sell'], batch_df['trans_shares'], 0)
    
    all_features = []
    
    for i, symbol in enumerate(symbols, 1):
        symbol_start_time = time.time()
        print(f"Processing {symbol} ({i}/{len(symbols)}) - {(i/len(symbols)*100):.1f}% of batch...")
        symbol_df = batch_df[batch_df['issuertradingsymbol'] == symbol].copy()
        symbol_df = symbol_df.sort_values('trans_date')
        
        if len(symbol_df) == 0:
            print(f"No data for {symbol}, skipping...")
            continue
        
        print(f"Found {len(symbol_df):,} transactions from {symbol_df['trans_date'].min().date()} to {symbol_df['trans_date'].max().date()}")
            
        min_date = symbol_df['trans_date'].min()
        max_date = symbol_df['trans_date'].max()
        date_range = pd.date_range(start=min_date, end=max_date, freq='D')
        
        # calculate features only for dates with recent activity
        active_dates = set(symbol_df['trans_date'].dt.date)
        max_window = max(windows)
        
        relevant_dates = []
        for current_date in date_range:
            if any(abs((current_date.date() - active_date).days) <= max_window 
                  for active_date in active_dates):
                relevant_dates.append(current_date)
        
        print(f"Processing {len(relevant_dates):,} relevant dates ({len(date_range):,} total days in range)...")
        
        dates_processed = 0
        last_progress_report = 0
        
        for current_date in relevant_dates:
            dates_processed += 1
            
            # For me to see progress on large symbols
            progress_threshold = max(len(relevant_dates) // 4, 1000)
            if dates_processed % progress_threshold == 0 or dates_processed == len(relevant_dates):
                percent_done = (dates_processed / len(relevant_dates)) * 100
                if percent_done - last_progress_report >= 25:  # Report every 25%
                    print(f"      📈 {symbol}: {percent_done:.0f}% complete ({dates_processed:,}/{len(relevant_dates):,} dates)")
                    last_progress_report = percent_done
            
            row_features = {'symbol': symbol, 'date': current_date}
            
            for window in windows:
                window_start = current_date - timedelta(days=window)
                window_data = symbol_df[
                    (symbol_df['trans_date'] >= window_start) & 
                    (symbol_df['trans_date'] <= current_date)
                ]
                
                if len(window_data) == 0:
                    row_features.update({
                        f'net_dollar_volume_{window}d': 0,
                        f'net_shares_{window}d': 0,
                        f'distinct_insiders_{window}d': 0,
                        f'buy_sell_ratio_{window}d': 0,
                        f'max_single_buy_{window}d': 0,
                        f'cluster_indicator_{window}d': 0,
                        f'days_since_last_buy_{window}d': np.nan,
                        f'avg_trade_vs_holdings_{window}d': 0,
                        f'total_trades_{window}d': 0,
                        f'buy_trades_{window}d': 0,
                        f'sell_trades_{window}d': 0,
                        f'insider_momentum_{window}d': 0
                    })
                else:
                    total_buys = window_data['buy_amount'].sum()
                    total_sells = window_data['sell_amount'].sum()
                    total_buy_shares = window_data['buy_shares'].sum()
                    total_sell_shares = window_data['sell_shares'].sum()
                    
                    net_dollar_volume = total_buys - total_sells
                    net_shares = total_buy_shares - total_sell_shares
                    distinct_insiders = window_data['rptownercik'].nunique()
                    buy_sell_ratio = total_buys / total_sells if total_sells > 0 else (np.inf if total_buys > 0 else 0)
                    max_single_buy = window_data['buy_amount'].max() if len(window_data[window_data['is_buy']]) > 0 else 0                    
                    
                    cluster_indicator = 0

                    buy_data = window_data[window_data['is_buy']]
                    if len(buy_data) >= 2:
                        for _, trade in buy_data.iterrows():
                            cluster_window = buy_data[
                                (buy_data['trans_date'] >= trade['trans_date']) &
                                (buy_data['trans_date'] <= trade['trans_date'] + timedelta(days=14))
                            ]
                            if cluster_window['rptownercik'].nunique() >= 2:
                                cluster_indicator = 1
                                break
                    
                    last_buy_data = window_data[window_data['is_buy']]
                    days_since_last_buy = np.nan
                    if len(last_buy_data) > 0:
                        last_buy_date = last_buy_data['trans_date'].max()
                        days_since_last_buy = (current_date - last_buy_date).days
                    
                    trade_vs_holdings_ratios = []
                    for _, trade in window_data.iterrows():
                        if trade['shrs_ownd_folwng_trans'] > 0 and trade['trans_shares'] > 0:
                            ratio = trade['trans_shares'] / trade['shrs_ownd_folwng_trans']
                            trade_vs_holdings_ratios.append(ratio)
                    avg_trade_vs_holdings = np.mean(trade_vs_holdings_ratios) if trade_vs_holdings_ratios else 0
                    
                    # counts
                    total_trades = len(window_data)
                    buy_trades = len(buy_data)
                    sell_trades = len(window_data[window_data['is_sell']])
                    
                    # trend in recent vs older activity within window
                    half_window = window // 2
                    recent_window_start = current_date - timedelta(days=half_window)
                    recent_data = window_data[window_data['trans_date'] >= recent_window_start]
                    older_data = window_data[window_data['trans_date'] < recent_window_start]
                    
                    recent_net = recent_data['buy_amount'].sum() - recent_data['sell_amount'].sum()
                    older_net = older_data['buy_amount'].sum() - older_data['sell_amount'].sum()
                    
                    # Momentum: positive if recent activity is more bullish than older activity
                    insider_momentum = recent_net - older_net
                    
                    row_features.update({
                        f'net_dollar_volume_{window}d': net_dollar_volume,
                        f'net_shares_{window}d': net_shares,
                        f'distinct_insiders_{window}d': distinct_insiders,
                        f'buy_sell_ratio_{window}d': buy_sell_ratio,
                        f'max_single_buy_{window}d': max_single_buy,
                        f'cluster_indicator_{window}d': cluster_indicator,
                        f'days_since_last_buy_{window}d': days_since_last_buy,
                        f'avg_trade_vs_holdings_{window}d': avg_trade_vs_holdings,
                        f'total_trades_{window}d': total_trades,
                        f'buy_trades_{window}d': buy_trades,
                        f'sell_trades_{window}d': sell_trades,
                        f'insider_momentum_{window}d': insider_momentum
                    })
            
            all_features.append(row_features)
        
        symbol_elapsed = time.time() - symbol_start_time
        symbol_features = len([f for f in all_features if f['symbol'] == symbol])
        print(f"{symbol} complete: {symbol_features:,} feature rows in {symbol_elapsed:.1f}s")
    
    features_df = pd.DataFrame(all_features)
    elapsed_time = time.time() - batch_start_time
    
    print(f"Batch {batch_name} complete: {len(features_df):,} rows in {elapsed_time:.1f}s")
    print(f"  Average processing speed: {len(features_df)/elapsed_time:.1f} rows/second")
    return features_df

def process_full_dataset(df: pd.DataFrame, 
                        batch_size: int = 50, 
                        windows: List[int] = [30, 60, 90],
                        output_file: str = None) -> pd.DataFrame:
    """
    Process the full dataset in batches and save results.
    
    Parameters:
        Full insider trading dataset
        Number of symbols to process per batch
        Rolling window periods in days
        Path to save the final parquet file
    """
    print("WORKING ON FULL DATASET")
    print(f"Dataset shape: {df.shape}")
    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_symbols = df['issuertradingsymbol'].value_counts()
    print(f"Total unique symbols: {len(all_symbols):,}")
    print(f"Processing in batches of {batch_size} symbols...")
    print(f"Rolling windows: {windows} days")
    
    top_symbols = all_symbols.head(10)
    print(f"\nTop 10 most active symbols:")
    for i, (symbol, count) in enumerate(top_symbols.items(), 1):
        print(f"  {i:2d}. {symbol}: {count:,} transactions")
    print()
    
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"../data/insider_features_{timestamp}.parquet"
    
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    all_features = []
    total_batches = (len(all_symbols) + batch_size - 1) // batch_size
    total_symbols_processed = 0
    
    print(f"Starting processing of {total_batches} batches...")
    print("=" * 80)
    
    # batches of 50
    for batch_num in range(total_batches):
        batch_start_time = time.time()
        start_idx = batch_num * batch_size
        end_idx = min(start_idx + batch_size, len(all_symbols))
        
        batch_symbols = all_symbols.index[start_idx:end_idx].tolist()
        batch_name = f"{batch_num + 1}/{total_batches}"
        
        overall_progress = ((batch_num) / total_batches) * 100
        
        print(f"\nBATCH {batch_name} ({overall_progress:.1f}% overall progress)")
        print(f"Symbols: {batch_symbols[:3]}{'...' if len(batch_symbols) > 3 else ''} ({len(batch_symbols)} total)")


        # Doesn't work well with variable batch times
        # if batch_num > 0:
        #     elapsed_total = time.time() - time.mktime(start_time.timetuple())
        #     avg_time_per_batch = elapsed_total / batch_num
        #     remaining_batches = total_batches - batch_num
        #     eta_seconds = remaining_batches * avg_time_per_batch
        #     eta = datetime.now() + timedelta(seconds=eta_seconds)
        #     print(f"ETA: {eta.strftime('%H:%M:%S')} (est. {eta_seconds/3600:.1f}h remaining)")
        
        try:
            batch_features = calculate_insider_features_batch(
                df, batch_symbols, windows, batch_name
            )
            
            if len(batch_features) > 0:
                all_features.append(batch_features)
                total_symbols_processed += len(batch_symbols)
                
                batch_elapsed = time.time() - batch_start_time
                print(f"Batch {batch_name} completed in {batch_elapsed:.1f}s")
                print(f"Progress: {total_symbols_processed}/{len(all_symbols)} symbols ({(total_symbols_processed/len(all_symbols)*100):.1f}%)")
                
                if (batch_num + 1) % 5 == 0:
                    print(f"\nSaving checkpoint after batch {batch_num + 1}...")
                    combined_features = pd.concat(all_features, ignore_index=True)
                    intermediate_file = output_file.replace('.parquet', f'_intermediate_batch_{batch_num + 1}.parquet')
                    combined_features.to_parquet(intermediate_file, index=False)
                    file_size_mb = os.path.getsize(intermediate_file) / (1024**2)
                    print(f"Checkpoint saved: {len(combined_features):,} rows ({file_size_mb:.1f} MB)")
                    print(f"File: {os.path.basename(intermediate_file)}")
            else:
                print(f"Batch {batch_name} generated no features")
            
        except Exception as e:
            print(f"Error processing batch {batch_name}: {str(e)}")
            continue
    
    print(f"\nCombining results from {len(all_features)} batches...")
    final_features = pd.concat(all_features, ignore_index=True)
    
    print(f"Saving final results...")
    final_features.to_parquet(output_file, index=False)
    
    # statistics
    end_time = datetime.now()
    total_duration = end_time - start_time
    file_size_mb = os.path.getsize(output_file) / (1024**2)

    print(f"\nFEATURE ENGINEERING COMPLETE!")
    print("=" * 80)
    print(f"Final dataset: {final_features.shape[0]:,} rows x {final_features.shape[1]} columns")
    print(f"Symbols processed: {final_features['symbol'].nunique():,}")
    print(f"Date range: {final_features['date'].min().date()} to {final_features['date'].max().date()}")
    print(f"Total duration: {total_duration}")
    print(f"Output file: {os.path.basename(output_file)} ({file_size_mb:.1f} MB)")
    print(f"Processing speed: {final_features.shape[0]/total_duration.total_seconds():.1f} rows/second")
    print("=" * 80)
    
    return final_features

def main():
    """Main function to run the feature engineering pipeline."""
    print("Starting Insider Trading Feature Engineering Pipeline...")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        df = load_data_from_db()
        
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(os.path.dirname(script_dir), 'data/temp')
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(data_dir, f"insider_features_{timestamp}.parquet")
        
        features_df = process_full_dataset(
            df, 
            batch_size=50,  
            windows=[30, 60, 90],
            output_file=output_file
        )

        print(f"\nSummary:")
        print(f"Processing completed successfully!")
        print(f"Generated {len(features_df):,} feature rows")
        print(f"Output file: {output_file}")
        print(f"File size: {os.path.getsize(output_file) / (1024**2):.1f} MB")
        
    except Exception as e:
        print(f"ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)