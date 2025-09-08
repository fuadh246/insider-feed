import pytest
from click.testing import CliRunner
from unittest.mock import patch, MagicMock
import pandas as pd
from cli.cli import cli

@pytest.fixture
def runner():
    return CliRunner()

# Helper DataFrame for mock returns
def make_df(cols, rows):
    return pd.DataFrame(rows, columns=cols)

# ---- list command ----
def test_list_command(runner):
    mock_df = make_df(['id', 'issuer_name'], [[1, 'TestIssuer']])
    with patch('cli.cli.run_query', return_value=mock_df) as rq:
        result = runner.invoke(cli, ['list', '--limit', '1'])
        assert result.exit_code == 0
        assert 'TestIssuer' in result.output
        rq.assert_called_once()

# ---- filter command ----
def test_filter_command_issuer(runner):
    mock_df = make_df(['id', 'issuer_name'], [[2, 'Microsoft']])
    with patch('cli.cli.run_query', return_value=mock_df) as rq:
        result = runner.invoke(cli, ['filter', '--issuer', 'Microsoft'])
        assert result.exit_code == 0
        assert 'Microsoft' in result.output
        rq.assert_called_once()

def test_filter_command_empty(runner):
    mock_df = make_df(['id', 'issuer_name'], [])
    with patch('cli.cli.run_query', return_value=mock_df):
        result = runner.invoke(cli, ['filter', '--issuer', 'None'])
        assert 'No results found' in result.output

# ---- get command ----
def test_get_command(runner):
    mock_df = make_df(['id', 'issuer_name'], [[42, 'Apple']])
    with patch('cli.cli.run_query', return_value=mock_df):
        result = runner.invoke(cli, ['get', '42'])
        assert 'Apple' in result.output
        assert 'Record ID 42' in result.output

# ---- dates command ----
def test_dates_count(runner):
    mock_df = make_df(['unique_days'], [[5]])
    with patch('cli.cli.run_query', return_value=mock_df):
        result = runner.invoke(cli, ['dates', '--count'])
        assert 'Unique Filed Dates' in result.output
        assert '5' in result.output

def test_dates_days(runner):
    mock_df = make_df(['filed_date'], [['2025-01-01'], ['2025-01-02']])
    with patch('cli.cli.run_query', return_value=mock_df):
        result = runner.invoke(cli, ['dates', '--days'])
        # The rich table title is split/padded, so check for column and data
        assert 'filed_date' in result.output
        assert '2025-01-01' in result.output
        assert '2025-01-02' in result.output

def test_dates_last_first(runner):
    last_df = make_df(['last_filed_date'], [['2025-09-07']])
    first_df = make_df(['first_filed_date'], [['2024-01-01']])
    with patch('cli.cli.run_query', return_value=last_df):
        result = runner.invoke(cli, ['dates', '--last_date'])
        assert 'Most Recent Filed Date' in result.output
        assert '2025-09-07' in result.output
    with patch('cli.cli.run_query', return_value=first_df):
        result = runner.invoke(cli, ['dates', '--first_date'])
        assert 'Earliest Filed Date' in result.output
        assert '2024-01-01' in result.output

def test_dates_invalid_option(runner):
    result = runner.invoke(cli, ['dates'])
    assert 'Please provide exactly one option' in result.output

# ---- export command ----
def test_export_command(runner):
    mock_df = make_df(['id', 'issuer_name'], [[1, 'TestIssuer']])
    with patch('cli.cli.run_query', return_value=mock_df):
        with patch.object(pd.DataFrame, 'to_csv') as to_csv:
            result = runner.invoke(cli, ['export', '--filename', 'test.csv', '--limit', '1'])
            assert 'Exported 1 rows to test.csv' in result.output
            to_csv.assert_called_once()
