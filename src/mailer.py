"""Sends the password-reset code by email, using any SMTP account (for example Gmail with an app password)."""

import smtplib
import ssl
from email.message import EmailMessage

from src import config


def configured() -> bool:
    return bool(config.SMTP_USER and config.SMTP_PASSWORD)


def send_otp(to: str, code: str, minutes: int) -> None:
    msg = EmailMessage()
    msg["Subject"] = f"{config.BOT_NAME}: your password reset code"
    msg["From"] = config.SMTP_USER
    msg["To"] = to
    msg.set_content(f"Your password reset code is {code}. It works for {minutes} minutes.\n\n"
                    "If you didn't ask for this, ignore this email. Your password has not changed.")
    with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=15) as server:
        server.starttls(context=ssl.create_default_context())
        server.login(config.SMTP_USER, config.SMTP_PASSWORD)
        server.send_message(msg)
