"""
SMS sending utility via email-to-SMS gateway.

Usage (import):
    from cli.sms import send_sms
    send_sms("alert", "This is a test message", caller="my_script")

Environment variables required:
    EMAIL_USER, EMAIL_APP_PASSWORD, PHONE_NUMBER
"""
__all__ = ["send_sms"]

import os
import smtplib
from dotenv import load_dotenv
import sys
import traceback
from utils.logging import get_logger
from typing import Optional

load_dotenv()

logger = get_logger("cli.sms")

def get_env_var(var_name: str) -> str:
    value = os.getenv(var_name)
    if not value:
        logger.error(f"Missing required environment variable: {var_name}")
        raise ValueError(f"Missing required environment variable: {var_name}")
    return value

def send_sms(message_type: str, body: str, caller: Optional[str] = None, recipient: Optional[str] = None) -> None:
    """
    Send an SMS message via email-to-SMS gateway.
    Args:
        message_type: Type of message (e.g., 'alert', 'info').
        body: Message body.
        caller: Optional caller context for logging.
        recipient: Optional override for recipient phone/email.
    """
    email = get_env_var("EMAIL_USER")
    password = get_env_var("EMAIL_APP_PASSWORD")
    to_number = recipient or get_env_var("PHONE_NUMBER")
    subject = f"{message_type.capitalize()} Notification"
    message = f"Subject: {subject}\n\n{body}"
    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(email, password)
            server.sendmail(email, to_number, message)
        print(f"✅ {message_type.capitalize()} message sent!")
        log_msg = f"Sent {message_type} message to {to_number}: {body}"
        if caller:
            log_msg += f" | Called from: {caller}"
        logger.info(log_msg)
    except Exception as e:
        log_msg = f"Failed to send {message_type} message to {to_number}: {body}. Error: {e}\n{traceback.format_exc()}"
        if caller:
            log_msg += f" | Called from: {caller}"
        logger.error(log_msg)
        print(f"❌ Failed to send {message_type} message. See log for details.")

def main():
    if len(sys.argv) < 3:
        print("Usage: python sms.py <message_type> <body> [caller] [recipient]")
        sys.exit(1)
    message_type = sys.argv[1]
    body = sys.argv[2]
    caller = sys.argv[3] if len(sys.argv) > 3 else None
    recipient = sys.argv[4] if len(sys.argv) > 4 else None
    send_sms(message_type, body, caller, recipient)

if __name__ == "__main__":
    main()
