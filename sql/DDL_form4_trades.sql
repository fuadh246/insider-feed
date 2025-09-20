-- 1. Create the table

drop table if exists form4_trades cascade;

create table form4_trades
(
    accession_number          text,
    issuertradingsymbol       text,
    issuername                text,
    filing_date               timestamp,
    period_of_report          timestamp,
    rptownercik               text,
    rptownername              text,
    rptowner_relationship     text,
    txn_kind                  text,
    nonderiv_trans_sk         text,
    deriv_trans_sk            text,
    security_title            text,
    trans_date                timestamp,
    trans_code                text,
    trans_acquired_disp_cd    text,
    trans_shares              double precision,
    trans_pricepershare       double precision,
    trans_total_value         double precision,
    shrs_ownd_folwng_trans    double precision,
    valu_ownd_folwng_trans    double precision,
    direct_indirect_ownership text
);

alter table form4_trades
    owner to fuadhassan;

