"""Accounts for the login page.

- The admin account comes from ADMIN_USERNAME / ADMIN_PASSWORD (.env or Streamlit secrets), so it survives redeploys.
- Users create an account on the login page. Passwords are salted and hashed with PBKDF2, then saved in
  logs/users.json. Nothing is stored in plain text.
- Admins can promote a user to admin, or remove an account, from the Admin console.
"""

import hashlib
import hmac
import json
import logging
import re
import secrets
import smtplib
import threading
from datetime import datetime, timezone
from functools import wraps

from src import config, mailer

ROLES = ("user", "admin")
MIN_PASSWORD = 6
DEFAULT_ADMIN_PASSWORD = "admin123"
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._@-]{2,39}$")
_ITERATIONS = 200_000

# Password reset: a 6-digit code emailed to the account, stored only as a salted hash.
OTP_MINUTES = 10
OTP_RESEND_SECONDS = 60
MAX_RESET_ATTEMPTS = 5
RESET_LOCK_MINUTES = 15
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
RESET_FAILED = (f"That code didn't work. Codes expire after {OTP_MINUTES} minutes, and after {MAX_RESET_ATTEMPTS} "
                f"wrong tries resets pause for {RESET_LOCK_MINUTES} minutes.")


class AuthError(ValueError):
    """A problem the login page can show to the person as is."""


MAX_LOGIN_FAILS = 5
LOGIN_LOCK_MINUTES = 15
_login_fails: dict[str, list[float]] = {}  # username -> times of recent wrong passwords
_lock = threading.RLock()


def _locked(func):
    """One read-modify-write of users.json at a time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with _lock:
            return func(*args, **kwargs)
    return wrapper


def _users_file():
    return config.LOG_DIR / "users.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), _ITERATIONS).hex()


def normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def load_users() -> dict[str, dict]:
    path = _users_file()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_users(users: dict) -> None:
    path = _users_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # write-then-rename, so a crash never leaves a half-written file


def _public(username: str, record: dict, role: str) -> dict:
    """What the app keeps about a signed-in person (never the hash)."""
    user = {"username": username, "name": record.get("name") or username, "role": role}
    if record.get("pw_version"):
        user["pw_version"] = record["pw_version"]
    return user


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def normalize_mobile(mobile: str) -> str:
    """Digits only, with an Indian +91 or leading 0 removed, so the same number always matches."""
    digits = re.sub(r"\D", "", mobile or "")
    if (len(digits) == 12 and digits.startswith("91")) or (len(digits) == 11 and digits.startswith("0")):
        digits = digits[-10:]
    return digits


def _contact(users: dict, username: str, email: str, mobile: str) -> dict:
    """Check an email and mobile number and that no other account uses them."""
    email, mobile = normalize_email(email), normalize_mobile(mobile)
    if not EMAIL_RE.match(email):
        raise AuthError("Please enter a valid email address.")
    if not 10 <= len(mobile) <= 15:
        raise AuthError("Please enter a valid mobile number.")
    for other, r in users.items():
        if other != username and (r.get("email") == email or r.get("mobile") == mobile):
            raise AuthError("That email or mobile number is already used by another account.")
    return {"email": email, "mobile": mobile}


@_locked
def set_contact(username: str, email: str, mobile: str) -> None:
    users = load_users()
    if username not in users:
        raise AuthError("No such user.")
    users[username].update(_contact(users, username, email, mobile))
    users[username].pop("otp", None)  # a code sent to the old email stops working
    _save_users(users)


@_locked
def register(name: str, username: str, password: str, confirm: str | None = None,
             email: str | None = None, mobile: str | None = None) -> dict:
    """Create a user account and return the signed-in user. Raises AuthError with a readable message."""
    name, username = (name or "").strip(), normalize_username(username)
    if not name:
        raise AuthError("Please enter your name.")
    if not USERNAME_RE.match(username):
        raise AuthError("Username must be 3 to 40 characters: letters, numbers, dots, dashes, underscores or @.")
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")
    if confirm is not None and password != confirm:
        raise AuthError("The two passwords don't match.")
    users = load_users()
    if username in users or username == config.ADMIN_USERNAME:
        raise AuthError("That username is already taken. Try signing in instead.")
    contact = {} if email is None and mobile is None else _contact(users, username, email, mobile)
    salt = secrets.token_hex(16)
    users[username] = {
        "name": name[:60], "role": "user", "salt": salt, "hash": _hash(password, salt),
        "created": _now(), "last_login": _now(), **contact,
    }
    try:
        _save_users(users)
    except OSError as e:
        raise AuthError(f"Could not save the account: {e}") from e
    return _public(username, users[username], "user")


def authenticate(username: str, password: str, as_role: str = "user") -> dict:
    """Sign in, pausing an account's sign-ins after too many wrong passwords."""
    key, now = normalize_username(username), datetime.now(timezone.utc).timestamp()
    with _lock:
        recent = [t for t in _login_fails.get(key, []) if now - t < LOGIN_LOCK_MINUTES * 60]
        if len(recent) >= MAX_LOGIN_FAILS:
            raise AuthError(f"Too many wrong tries. Please wait {LOGIN_LOCK_MINUTES} minutes.")
        try:
            user = _check_password(username, password, as_role)
        except AuthError as e:
            if password and str(e).startswith("Wrong"):
                _login_fails[key] = recent + [now]
            raise
        _login_fails.pop(key, None)
        return user


def _check_password(username: str, password: str, as_role: str) -> dict:
    """Sign in to the user portal or the admin console. Returns the signed-in user or raises AuthError.

    Any account can open the user portal; only admin accounts can open the admin console.
    """
    if as_role not in ROLES:
        raise AuthError("Unknown portal.")
    username, password = normalize_username(username), password or ""
    if not username or not password:
        raise AuthError("Enter your username and password.")

    if username == config.ADMIN_USERNAME:
        if using_default_admin_password():
            raise AuthError("The built-in admin is off until ADMIN_PASSWORD is set in .env or the app's secrets.")
        if hmac.compare_digest(password.encode("utf-8"), config.ADMIN_PASSWORD.encode("utf-8")):
            return {"username": username, "name": config.ADMIN_DISPLAY_NAME, "role": as_role}
        raise AuthError("Wrong username or password.")

    users = load_users()
    record = users.get(username)
    if not record or not record.get("salt") or not hmac.compare_digest(_hash(password, record["salt"]), record["hash"]):
        raise AuthError("Wrong username or password.")
    if as_role == "admin" and record.get("role") != "admin":
        raise AuthError("This account doesn't have admin access. Sign in on the User tab, or ask an admin.")
    record["last_login"] = _now()
    try:
        _save_users(users)
    except OSError:
        pass  # read-only deploys can still sign in
    return _public(username, record, as_role)


def still_valid(user: dict | None) -> bool:
    """A remembered sign-in only counts while the account exists and still has the role it signed in with."""
    if not user or user.get("role") not in ROLES:
        return False
    if user.get("username") == config.ADMIN_USERNAME:
        return not using_default_admin_password()
    record = load_users().get(user.get("username", ""))
    if not record or record.get("pw_version", 0) != user.get("pw_version", 0):
        return False  # removed, or the password was reset since this sign-in
    return user["role"] == "user" or record.get("role") == "admin"


# --- forgot password --------------------------------------------------------------


def _find(users: dict, identifier: str) -> str | None:
    """The username that owns this email address or mobile number."""
    identifier = (identifier or "").strip()
    key, value = (("email", normalize_email(identifier)) if "@" in identifier
                  else ("mobile", normalize_mobile(identifier)))
    return next((u for u, r in users.items() if value and r.get(key) == value), None)


def request_otp(identifier: str) -> None:
    """Email a reset code to the matching account. Says nothing about whether an account matched."""
    if not mailer.configured():
        raise AuthError("Password reset by email isn't set up yet. Please contact your admin.")
    with _lock:
        pending = _new_code(identifier)
    if pending:  # send outside the lock: email can be slow
        try:
            mailer.send_otp(*pending, OTP_MINUTES)
        except (OSError, smtplib.SMTPException):
            logging.getLogger(__name__).exception("Could not send the reset email")


def _new_code(identifier: str) -> tuple[str, str] | None:
    users = load_users()
    username = _find(users, identifier)
    if not username:
        return None
    record, now = users[username], datetime.now(timezone.utc).timestamp()
    if record.get("reset_locked_until", 0) > now or now - record.get("otp", {}).get("sent", 0) < OTP_RESEND_SECONDS:
        return None
    code, salt = f"{secrets.randbelow(10 ** 6):06d}", secrets.token_hex(16)
    record["otp"] = {"salt": salt, "hash": _hash(code, salt), "sent": now}
    _save_users(users)
    return record["email"], code


@_locked
def reset_password(identifier: str, code: str, password: str, confirm: str) -> str:
    """Set a new password using the emailed code. Returns the username."""
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")
    if password != confirm:
        raise AuthError("The two passwords don't match.")
    users = load_users()
    username = _find(users, identifier)
    record = users.get(username) if username else None
    now = datetime.now(timezone.utc).timestamp()
    otp = record.get("otp") if record else None
    if not otp or now - otp["sent"] > OTP_MINUTES * 60 or record.get("reset_locked_until", 0) > now:
        raise AuthError(RESET_FAILED)
    if not hmac.compare_digest(_hash((code or "").strip(), otp["salt"]), otp["hash"]):
        record["reset_fails"] = record.get("reset_fails", 0) + 1
        if record["reset_fails"] >= MAX_RESET_ATTEMPTS:
            record.update(reset_fails=0, reset_locked_until=now + RESET_LOCK_MINUTES * 60)
        _save_users(users)
        raise AuthError(RESET_FAILED)
    salt = secrets.token_hex(16)
    record.update(salt=salt, hash=_hash(password, salt), pw_version=record.get("pw_version", 0) + 1,
                  reset_fails=0, reset_locked_until=0)
    del record["otp"]
    _save_users(users)
    return username


# --- admin console ---------------------------------------------------------------


def list_users() -> list[dict]:
    rows = [{"username": config.ADMIN_USERNAME, "name": config.ADMIN_DISPLAY_NAME, "role": "admin",
             "created": None, "last_login": None, "builtin": True}]
    for username, r in sorted(load_users().items(), key=lambda kv: kv[1].get("created") or ""):
        rows.append({"username": username, "name": r.get("name", username), "role": r.get("role", "user"),
                     "created": r.get("created"), "last_login": r.get("last_login"), "builtin": False,
                     "email": r.get("email", ""), "mobile": r.get("mobile", "")})
    return rows


@_locked
def set_role(username: str, role: str) -> None:
    if role not in ROLES:
        raise AuthError("Unknown role.")
    users = load_users()
    if username not in users:
        raise AuthError("The built-in admin can't be changed here." if username == config.ADMIN_USERNAME
                        else "No such user.")
    users[username]["role"] = role
    _save_users(users)


@_locked
def delete_user(username: str) -> None:
    users = load_users()
    if username not in users:
        raise AuthError("The built-in admin can't be removed." if username == config.ADMIN_USERNAME
                        else "No such user.")
    del users[username]
    _save_users(users)


def using_default_admin_password() -> bool:
    return config.ADMIN_PASSWORD == DEFAULT_ADMIN_PASSWORD
