-- SQL DDL to create the filing_table
-- This table stores information about SEC Form 4 filings
-- Stored them in PostgresSQL stock.filing_table

-- undo (danger: deletes the table and data!)
drop table if exists filing_table cascade;

create table filing_table
(
    id                          serial primary key,
    filed_date                 date,
    issuer_name                 text,
    issuer_cik                  integer,
    issuer_symbol               text,
    owner_cik                   integer,
    owner_name                  text,
    security_title              text,
    transaction_date            date,
    transaction_code            text,
    transaction_shares          float,
    transaction_price_per_share float,
    shares_after_transaction    float
);