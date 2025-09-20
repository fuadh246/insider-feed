from unittest.mock import patch, MagicMock
from cli.sms import send_sms, SMSConfig, validate_message_params, create_sms_config
import pytest


def test_validate_message_params():
    """Test message parameter validation."""
    # Valid parameters should not raise
    validate_message_params("alert", "test message")
    
    # Invalid parameters should raise ValueError
    with pytest.raises(ValueError, match="message_type cannot be empty"):
        validate_message_params("", "test message")
    
    with pytest.raises(ValueError, match="message_type cannot be empty"):
        validate_message_params("   ", "test message")
    
    with pytest.raises(ValueError, match="message body cannot be empty"):
        validate_message_params("alert", "")
    
    with pytest.raises(ValueError, match="message body cannot be empty"):
        validate_message_params("alert", "   ")


def test_sms_config():
    """Test SMS configuration creation."""
    config = SMSConfig(
        email_user="test@example.com",
        email_password="password",
        phone_number="1234567890@txt.att.net"
    )
    assert config.smtp_server == "smtp.gmail.com"
    assert config.smtp_port == 587
    assert config.retry_count == 3


def test_send_sms_success():
    """Test successful SMS sending."""
    config = SMSConfig(
        email_user="test@example.com",
        email_password="password",
        phone_number="1234567890@txt.att.net"
    )
    
    with patch('smtplib.SMTP') as mock_smtp:
        mock_server = MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_server
        
        result = send_sms(
            "alert", 
            "This is a test message", 
            caller="test_caller", 
            recipient="test@carrier.com",
            config=config
        )
        
        assert result is True
        mock_smtp.assert_called_with("smtp.gmail.com", 587)
        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with("test@example.com", "password")
        mock_server.sendmail.assert_called_once()


def test_send_sms_failure():
    """Test SMS sending failure and retry logic."""
    config = SMSConfig(
        email_user="test@example.com",
        email_password="password",
        phone_number="1234567890@txt.att.net",
        retry_count=2
    )
    
    with patch('smtplib.SMTP', side_effect=Exception("SMTP error")) as mock_smtp:
        result = send_sms(
            "alert", 
            "This is a test message", 
            caller="test_caller", 
            recipient="test@carrier.com",
            config=config
        )
        
        assert result is False
        # Should have been called 2 times due to retry
        assert mock_smtp.call_count == 2


def test_send_sms_validation_error():
    """Test SMS sending with validation errors."""
    config = SMSConfig(
        email_user="test@example.com",
        email_password="password",
        phone_number="1234567890@txt.att.net"
    )
    
    # Empty message type should return False
    result = send_sms("", "test message", config=config)
    assert result is False
    
    # Empty body should return False
    result = send_sms("alert", "", config=config)
    assert result is False


def test_send_sms_with_env_vars():
    """Test SMS sending using environment variables."""
    with patch.dict('os.environ', {
        'EMAIL_USER': 'test@example.com',
        'EMAIL_APP_PASSWORD': 'password',
        'PHONE_NUMBER': '1234567890@txt.att.net'
    }):
        with patch('smtplib.SMTP') as mock_smtp:
            mock_server = MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_server
            
            result = send_sms("alert", "Test message")
            
            assert result is True
            mock_smtp.assert_called_with("smtp.gmail.com", 587)


def test_send_sms_partial_failure_then_success():
    """Test retry logic with eventual success."""
    config = SMSConfig(
        email_user="test@example.com",
        email_password="password",
        phone_number="1234567890@txt.att.net",
        retry_count=3,
        retry_delay=0.01  # Fast retry for testing
    )
    
    # Mock SMTP to fail twice, then succeed
    with patch('smtplib.SMTP') as mock_smtp:
        mock_server = MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_server
        
        # Make login fail twice, then succeed
        mock_server.login.side_effect = [
            Exception("Connection error"),
            Exception("Timeout"),
            None  # Success on third attempt
        ]
        
        result = send_sms("alert", "Test message", config=config)
        
        assert result is True
        # Should have been called 3 times (2 failures + 1 success)
        assert mock_smtp.call_count == 3
