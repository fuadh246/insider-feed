"""
SMS sending utility via email-to-SMS gateway.

This module provides functionality to send SMS messages through email-to-SMS gateways
like those provided by mobile carriers. It supports retry logic, flexible configuration,
and proper error handling.

Usage (import):
    from cli.sms import send_sms
    send_sms("alert", "This is a test message", caller="my_script")

Usage (with custom configuration):
    from cli.sms import send_sms, SMSConfig
    config = SMSConfig(
        email_user="user@gmail.com",
        email_password="app_password",
        phone_number="1234567890@txt.att.net",
        retry_count=5
    )
    send_sms("alert", "Custom config message", config=config)

Environment variables required:
    EMAIL_USER - Gmail account for sending
    EMAIL_APP_PASSWORD - Gmail app password (not regular password)
    PHONE_NUMBER - Recipient's SMS gateway email (e.g., 1234567890@txt.att.net)

Optional environment variables:
    SMTP_SERVER - SMTP server (default: smtp.gmail.com)
    SMTP_PORT - SMTP port (default: 587)
    SMS_RETRY_COUNT - Number of retry attempts (default: 3)

Common SMS Gateway Formats:
    AT&T: 1234567890@txt.att.net
    Verizon: 1234567890@vtext.com
    T-Mobile: 1234567890@tmomail.net
    Sprint: 1234567890@messaging.sprintpcs.com
"""
__all__ = ["send_sms", "SMSConfig", "get_sms_gateway_formats", "format_phone_for_sms"]

import os
import smtplib
import time
from dataclasses import dataclass
from dotenv import load_dotenv
import sys
import traceback
from utils.custom_logging import get_logger
from typing import Optional, Dict, Any
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

load_dotenv()

logger = get_logger("cli.sms")


def get_sms_gateway_formats() -> Dict[str, str]:
    """
    Return common SMS gateway email formats for major carriers.
    
    Returns:
        Dict mapping carrier names to SMS gateway format strings.
        Use format string with phone number: format_string.format(phone_number)
    """
    return {
        "AT&T": "{phone_number}@txt.att.net",
        "Verizon": "{phone_number}@vtext.com", 
        "T-Mobile": "{phone_number}@tmomail.net",
        "Sprint": "{phone_number}@messaging.sprintpcs.com",
        "US Cellular": "{phone_number}@email.uscc.net",
        "Boost Mobile": "{phone_number}@sms.myboostmobile.com",
        "Cricket": "{phone_number}@sms.cricketwireless.net",
        "MetroPCS": "{phone_number}@mymetropcs.com"
    }


def format_phone_for_sms(phone_number: str, carrier: str) -> str:
    """
    Format a phone number for SMS gateway based on carrier.
    
    Args:
        phone_number: Phone number (digits only, e.g., "1234567890")
        carrier: Carrier name (case insensitive)
        
    Returns:
        Formatted SMS gateway email address
        
    Raises:
        ValueError: If carrier is not supported
    """
    # Clean phone number (remove non-digits)
    clean_phone = ''.join(filter(str.isdigit, phone_number))
    
    if len(clean_phone) != 10:
        raise ValueError(f"Phone number must be 10 digits, got {len(clean_phone)}")
    
    gateways = get_sms_gateway_formats()
    carrier_upper = carrier.upper()
    
    for known_carrier, format_str in gateways.items():
        if known_carrier.upper() == carrier_upper:
            return format_str.format(phone_number=clean_phone)
    
    raise ValueError(f"Unsupported carrier: {carrier}. Supported carriers: {list(gateways.keys())}")



@dataclass
class SMSConfig:
    """Configuration class for SMS settings."""
    email_user: str
    email_password: str
    phone_number: str
    smtp_server: str = "smtp.gmail.com"
    smtp_port: int = 587
    retry_count: int = 3
    retry_delay: float = 1.0

def get_env_var(var_name: str, default: Optional[str] = None, required: bool = True) -> str:
    """Get environment variable with improved error handling."""
    value = os.getenv(var_name, default)
    if required and not value:
        logger.error(f"Missing required environment variable: {var_name}")
        raise ValueError(f"Missing required environment variable: {var_name}")
    return value or ""


def create_sms_config(
    email_user: Optional[str] = None,
    email_password: Optional[str] = None, 
    phone_number: Optional[str] = None,
    smtp_server: Optional[str] = None,
    smtp_port: Optional[int] = None,
    retry_count: Optional[int] = None
) -> SMSConfig:
    """Create SMS configuration from environment variables or provided values."""
    return SMSConfig(
        email_user=email_user or get_env_var("EMAIL_USER"),
        email_password=email_password or get_env_var("EMAIL_APP_PASSWORD"),
        phone_number=phone_number or get_env_var("PHONE_NUMBER"),
        smtp_server=smtp_server or get_env_var("SMTP_SERVER", "smtp.gmail.com", required=False),
        smtp_port=smtp_port or int(get_env_var("SMTP_PORT", "587", required=False)),
        retry_count=retry_count or int(get_env_var("SMS_RETRY_COUNT", "3", required=False))
    )


def validate_message_params(message_type: str, body: str) -> None:
    """Validate message parameters."""
    if not message_type or not message_type.strip():
        raise ValueError("message_type cannot be empty")
    
    if not body or not body.strip():
        raise ValueError("message body cannot be empty")
    
    if len(body) > 1600:  # SMS limit via email is typically around 1600 chars
        logger.warning(f"Message body is {len(body)} characters, which may be truncated")


def create_email_message(message_type: str, body: str, sender: str, recipient: str) -> str:
    """Create properly formatted email message for SMS gateway."""
    msg = MIMEMultipart()
    msg['From'] = sender
    msg['To'] = recipient
    msg['Subject'] = f"{message_type.capitalize()}"
    
    # Add body
    msg.attach(MIMEText(body, 'plain'))
    
    return msg.as_string()

def send_sms(
    message_type: str, 
    body: str, 
    caller: Optional[str] = None, 
    recipient: Optional[str] = None,
    config: Optional[SMSConfig] = None
) -> bool:
    """
    Send an SMS message via email-to-SMS gateway.
    
    Args:
        message_type: Type of message (e.g., 'alert', 'info').
        body: Message body.
        caller: Optional caller context for logging.
        recipient: Optional override for recipient phone/email.
        config: Optional SMS configuration. If not provided, created from env vars.
        
    Returns:
        bool: True if message was sent successfully, False otherwise.
    """
    try:
        # Validate input parameters
        validate_message_params(message_type, body)
        
        # Create or use provided configuration
        if config is None:
            config = create_sms_config()
        
        # Determine recipient
        to_number = recipient or config.phone_number
        
        # Create properly formatted email message
        message = create_email_message(message_type, body, config.email_user, to_number)
        
        # Attempt to send with retry logic
        last_exception = None
        for attempt in range(config.retry_count):
            try:
                with smtplib.SMTP(config.smtp_server, config.smtp_port) as server:
                    server.starttls()
                    server.login(config.email_user, config.email_password)
                    server.sendmail(config.email_user, to_number, message)
                
                # Success
                print(f"✅ {message_type.capitalize()} message sent!")
                log_msg = f"Sent {message_type} message to {to_number}: \n{body}"
                if caller:
                    log_msg += f" | Called from: {caller}"
                logger.info(log_msg)
                return True
                
            except Exception as e:
                last_exception = e
                if attempt < config.retry_count - 1:  # Not the last attempt
                    logger.warning(f"Attempt {attempt + 1} failed, retrying: {e}")
                    time.sleep(config.retry_delay)
                    continue
                else:
                    break  # Last attempt failed, exit retry loop
        
        # All attempts failed
        log_msg = (
            f"Failed to send {message_type} message to {to_number} after {config.retry_count} attempts: "
            f"{body}. Final error: {last_exception}\n{traceback.format_exc()}"
        )
        if caller:
            log_msg += f" | Called from: {caller}"
        logger.error(log_msg)
        print(f"❌ Failed to send {message_type} message after {config.retry_count} attempts. See log for details.")
        return False
        
    except Exception as e:
        # Configuration or validation error
        log_msg = f"Failed to send {message_type} message: Configuration error: {e}"
        if caller:
            log_msg += f" | Called from: {caller}"
        logger.error(log_msg)
        print(f"❌ Failed to send {message_type} message: {e}")
        return False

def main():
    """CLI entry point for sending SMS messages."""
    if len(sys.argv) < 3:
        print("Usage: python sms.py <message_type> <body> [caller] [recipient]")
        print("\nExamples:")
        print("  python sms.py alert 'Server is down'")
        print("  python sms.py info 'Daily report ready' monitoring_script")
        print("  python sms.py error 'Database error' backup_script user@carrier.com")
        print("\nSupported SMS Gateway Formats:")
        gateways = get_sms_gateway_formats()
        for carrier, format_str in gateways.items():
            print(f"  {carrier}: {format_str.replace('{phone_number}', '1234567890')}")
        print("\nEnvironment Variables Required:")
        print("  EMAIL_USER, EMAIL_APP_PASSWORD, PHONE_NUMBER")
        print("\nOptional Environment Variables:")
        print("  SMTP_SERVER (default: smtp.gmail.com)")
        print("  SMTP_PORT (default: 587)")
        print("  SMS_RETRY_COUNT (default: 3)")
        sys.exit(1)
    
    message_type = sys.argv[1]
    body = sys.argv[2]
    caller = sys.argv[3] if len(sys.argv) > 3 else None
    recipient = sys.argv[4] if len(sys.argv) > 4 else None
    
    success = send_sms(message_type, body, caller, recipient)
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()