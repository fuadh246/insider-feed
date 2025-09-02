from unittest.mock import patch, MagicMock
from cli.sms import send_sms

def test_send_sms_success():
    with patch('smtplib.SMTP') as mock_smtp:
        mock_server = MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_server
        send_sms("alert", "This is a test message", caller="test_caller", recipient="test@carrier.com")
        mock_smtp.assert_called_with("smtp.gmail.com", 587)
        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once()
        mock_server.sendmail.assert_called_once()

def test_send_sms_failure():
    with patch('smtplib.SMTP', side_effect=Exception("SMTP error")) as mock_smtp:
        # Should not raise, just print/log error
        send_sms("alert", "This is a test message", caller="test_caller", recipient="test@carrier.com")
        mock_smtp.assert_called_with("smtp.gmail.com", 587)
