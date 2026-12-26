"""Saves your Resend settings to .env and sends a test email. Run from the project folder."""

import getpass
import urllib.error
from pathlib import Path

if not Path("app.py").exists():
    raise SystemExit("Put this file in the project folder (the one with app.py) and run it there.")

key = getpass.getpass("Paste your new Resend API key (it stays hidden), then press Enter: ").strip()
if not key.startswith("re_"):
    raise SystemExit("That doesn't look like a Resend key (it should start with re_). Nothing was changed.")
to = input("Email address of your Resend account, for the test: ").strip()

env = Path(".env")
lines = env.read_text(encoding="utf-8-sig").splitlines() if env.exists() else []
lines = [l for l in lines if not l.strip().startswith(("RESEND_API_KEY", "RESEND_FROM"))]
lines += [f"RESEND_API_KEY={key}", "RESEND_FROM=onboarding@resend.dev"]
env.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Saved to", env.resolve())

from src import config, mailer  # noqa: E402  (imported after .env is written)

config.RESEND_API_KEY, config.RESEND_FROM = key, "onboarding@resend.dev"
try:
    mailer.send_otp(to, "000000", 10)
except urllib.error.HTTPError as e:
    print("Resend refused the email:", e.code, e.read().decode(errors="replace"))
except OSError as e:
    print("Could not reach Resend:", e)
else:
    print("Test email sent. Check your inbox and spam folder. Now restart the app.")
