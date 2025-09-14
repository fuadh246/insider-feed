-- 1. Create the table

drop table if exists form4_trades cascade;

create table form4_trades
(
    "ACCESSION_NUMBER"          text,
    "ISSUERTRADINGSYMBOL"       text,
    "ISSUERNAME"                text,
    "FILING_DATE"               timestamp,
    "PERIOD_OF_REPORT"          timestamp,
    "RPTOWNERCIK"               text,
    "RPTOWNERNAME"              text,
    "RPTOWNER_RELATIONSHIP"     text,
    "TXN_KIND"                  text,
    "NONDERIV_TRANS_SK"         text,
    "DERIV_TRANS_SK"            text,
    "SECURITY_TITLE"            text,
    "TRANS_DATE"                timestamp,
    "TRANS_CODE"                text,
    "TRANS_ACQUIRED_DISP_CD"    text,
    "TRANS_SHARES"              double precision,
    "TRANS_PRICEPERSHARE"       double precision,
    "TRANS_TOTAL_VALUE"         double precision,
    "SHRS_OWND_FOLWNG_TRANS"    double precision,
    "VALU_OWND_FOLWNG_TRANS"    double precision,
    "DIRECT_INDIRECT_OWNERSHIP" text
);

alter table form4_trades
    owner to fuadhassan;

