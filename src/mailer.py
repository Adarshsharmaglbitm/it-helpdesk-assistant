"""Sends the password-reset code by email: through Resend if RESEND_API_KEY is set, otherwise through SMTP."""

import json
import smtplib
import ssl
import urllib.request
from email.message import EmailMessage

from src import config

RESEND_URL = "https://api.resend.com/emails"


def configured() -> bool:
    return bool(config.RESEND_API_KEY or (config.SMTP_USER and config.SMTP_PASSWORD))


def _send_resend(to: str, subject: str, text: str) -> None:
    body = {"from": config.RESEND_FROM, "to": [to], "subject": subject, "text": text}
    request = urllib.request.Request(
        RESEND_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {config.RESEND_API_KEY}", "Content-Type": "application/json",
                 "User-Agent": "it-helpdesk-assistant"},  # Resend rejects requests without a User-Agent
    )
    with urllib.request.urlopen(request, timeout=15):  # raises an OSError subclass on failure
        pass


def send_otp(to: str, code: str, minutes: int) -> None:
    subject = f"{config.BOT_NAME}: your password reset code"
    text = (f"Your password reset code is {code}. It works for {minutes} minutes.\n\n"
            "If you didn't ask for this, ignore this email. Your password has not changed.")
    if config.RESEND_API_KEY:
        _send_resend(to, subject, text)
        return
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, config.SMTP_USER, to
    msg.set_content(text)
    with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=15) as server:
        server.starttls(context=ssl.create_default_context())
        server.login(config.SMTP_USER, config.SMTP_PASSWORD)
        server.send_message(msg)
