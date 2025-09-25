import pandas as pd
import plotly.express as px
import streamlit as st


# Load data

@st.cache_data
def load_data():
    df = pd.read_parquet("../data/trades_data/cleaned_data.parquet")
    df['filing_date'] = pd.to_datetime(df['filing_date'])
    return df

df = load_data()


# Sidebar filters

st.sidebar.header("Filters")

# Symbol selection
all_symbols = df['issuertradingsymbol'].dropna().unique()
symbol = st.sidebar.selectbox("Choose a stock symbol", sorted(all_symbols), index=0)

# Date range
min_date = df['filing_date'].min()
max_date = df['filing_date'].max()
date_range = st.sidebar.date_input("Select date range", [min_date, max_date])

# Transaction type
txn_types = ['All'] + sorted(df['trans_code'].dropna().unique().tolist())
txn_type = st.sidebar.selectbox("Transaction Code", txn_types)

# Owner relationship filter
relationships = ['All'] + sorted(df['rptowner_relationship'].dropna().unique().tolist())
owner_type = st.sidebar.selectbox("Owner Relationship", relationships)


# Filter data based on selections

filtered_df = df[df['issuertradingsymbol'] == symbol]

# Date filter
filtered_df = filtered_df[(filtered_df['filing_date'] >= pd.to_datetime(date_range[0])) &
                          (filtered_df['filing_date'] <= pd.to_datetime(date_range[1]))]

# Transaction type filter
if txn_type != 'All':
    filtered_df = filtered_df[filtered_df['trans_acquired_disp_cd'] == txn_type]

# Owner relationship filter
if owner_type != 'All':
    filtered_df = filtered_df[filtered_df['rptowner_relationship'] == owner_type]

if filtered_df.empty:
    st.warning(f"No data found for {symbol} with the selected filters.")
    st.stop()


# Aggregate daily metrics

daily_metrics = filtered_df.groupby('filing_date').agg({
    'trans_shares': 'sum',
    'trans_pricepershare': 'mean',
    'trans_total_value': 'sum',
    'accession_number': 'count'
}).reset_index()


# Top insiders

top_insiders = (filtered_df.groupby('rptownername')
                .agg({'accession_number':'count'})
                .reset_index()
                .sort_values('accession_number', ascending=False)
                .head(10))


# Plots

st.title(f"Insider Transactions Dashboard: {symbol}")

# Transaction Volume
fig_volume = px.line(daily_metrics, x='filing_date', y='trans_shares',
                     markers=True, title='Transaction Volume (Shares)')
fig_volume.update_xaxes(dtick="M3", tickformat="%Y-%m")
st.plotly_chart(fig_volume, use_container_width=True)

# Average Price per Share
fig_price = px.line(daily_metrics, x='filing_date', y='trans_pricepershare',
                    markers=True, title='Average Price per Share', color_discrete_sequence=['green'])
fig_price.update_xaxes(dtick="M3", tickformat="%Y-%m")
st.plotly_chart(fig_price, use_container_width=True)

# Number of Transactions
fig_count = px.line(daily_metrics, x='filing_date', y='accession_number',
                    markers=True, title='Number of Transactions', color_discrete_sequence=['red'])
fig_count.update_xaxes(dtick="M3", tickformat="%Y-%m")
st.plotly_chart(fig_count, use_container_width=True)

# Total Transaction Value
fig_value = px.line(daily_metrics, x='filing_date', y='trans_total_value',
                    markers=True, title='Total Transaction Value ($)', color_discrete_sequence=['orange'])
fig_value.update_xaxes(dtick="M3", tickformat="%Y-%m")
st.plotly_chart(fig_value, use_container_width=True)

# Ownership type pie chart
ownership_counts = filtered_df['direct_indirect_ownership'].value_counts().reset_index()
ownership_counts.columns = ['Ownership Type', 'Count']
fig_ownership = px.pie(ownership_counts, names='Ownership Type', values='Count',
                       title='Direct vs Indirect Ownership')
st.plotly_chart(fig_ownership, use_container_width=True)

# Top insiders by number of transactions
fig_insiders = px.bar(top_insiders, x='rptownername', y='accession_number',
                      title='Top 10 Most Active Insiders',
                      labels={'rptownername':'Insider Name', 'accession_number':'Number of Transactions'})
st.plotly_chart(fig_insiders, use_container_width=True)


# streamlit run insider_dashboard.py