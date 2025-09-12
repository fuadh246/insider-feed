-- 1. Create the table

drop table if exists form4_trades cascade;

CREATE TABLE form4_trades (
                              id SERIAL PRIMARY KEY,
                              ACCESSION_NUMBER TEXT NOT NULL,
                              ISSUERTRADINGSYMBOL TEXT,
                              ISSUERNAME TEXT,
                              FILING_DATE DATE,
                              PERIOD_OF_REPORT DATE,
                              RPTOWNERCIK TEXT,
                              RPTOWNERNAME TEXT,
                              RPTOWNER_RELATIONSHIP TEXT,
                              TXN_KIND TEXT, -- 'NONDERIV' or 'DERIV'
                              NONDERIV_TRANS_SK INTEGER,
                              DERIV_TRANS_SK INTEGER,
                              SECURITY_TITLE TEXT,
                              TRANS_DATE DATE,
                              TRANS_CODE TEXT,
                              TRANS_ACQUIRED_DISP_CD TEXT,
                              TRANS_SHARES NUMERIC,
                              TRANS_PRICEPERSHARE NUMERIC,
                              TRANS_TOTAL_VALUE NUMERIC,
                              SHRS_OWND_FOLWNG_TRANS NUMERIC,
                              VALU_OWND_FOLWNG_TRANS NUMERIC,
                              DIRECT_INDIRECT_OWNERSHIP TEXT
);

-- 2. Grant permissions to all users (or a specific role)
-- Grant SELECT, INSERT, UPDATE, DELETE to everyone
GRANT SELECT, INSERT, UPDATE, DELETE ON form4_trades TO PUBLIC;

-- If you have a specific role/user, e.g., 'data_user', you can do:
-- GRANT SELECT, INSERT, UPDATE, DELETE ON form4_trades TO data_user;

-- 3. Create indexes for faster queries
CREATE INDEX idx_issuer_transdate ON form4_trades (ISSUERTRADINGSYMBOL, TRANS_DATE);
CREATE INDEX idx_accession_number ON form4_trades (ACCESSION_NUMBER);

-- 4. Optional: index by FILING_DATE
CREATE INDEX idx_owner_cik ON form4_trades (FILING_DATE);
