#!/usr/bin/env python3
"""Local identity, sign-in, and access control: two roles, admin and employee.

Accounts, scrypt password hashes and roles live in one JSON file (ACCESS_POLICY_PATH). The file carries an HMAC tag made
with a local signing key (ACCESS_KEY_PATH); if it is edited outside this module, every check fails closed.

Employees ask questions, and answers that pass every check are released to them. Administrators can also review other
people's held answers and manage accounts, workspaces and indexing. What documents an account may read follows its role:
administrators read every clearance level, employees only public ones. Only administrators change accounts, and the last
administrator cannot be removed or demoted.

A policy file written by an earlier version is refused, never converted: converting its grants and groups could turn a
denial into access.

Identity crosses into the pipeline as an HMAC-signed session token, never as a bare name.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from collections.abc import Callable
from typing import Any, TypeVar

import pyotp
from cryptography.exceptions import InvalidTag

try:  # advisory file locking for the policy file (POSIX)
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

from rag_lab.security.audit import count_events_since, last_event_time
from rag_lab.security.audit import record as audit_record
from rag_lab.config import settings
from rag_lab.security.vault import load_or_create_key, open_text, seal_text

PERMISSIONS = ("query", "review", "auto_approve")
ROLE_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "admin": ("auto_approve", "query", "review"),
    "employee": ("auto_approve", "query"),
}
ROLES = tuple(ROLE_PERMISSIONS)
POLICY_VERSION = 4
# Two levels, set by the knowledge-base folder a file is in.
CLEARANCE_LEVELS = ("public", "secret")
FOLDER_CLEARANCE = {"everyone": "public", "admins": "secret"}
DEFAULT_CLEARANCE = "public"
# What each role may read.
ROLE_CLEARANCE = {"admin": CLEARANCE_LEVELS[-1], "employee": DEFAULT_CLEARANCE}
MIN_PASSWORD_LENGTH = 12
LOCKOUT_MAX_FAILURES = 5
LOCKOUT_WINDOW_SECONDS = 15 * 60
TOKEN_TTL_SECONDS = 8 * 60 * 60
IDLE_TIMEOUT_SECONDS = 30 * 60
TOTP_ISSUER = "Local RAG Lab"
TOTP_WINDOW = 1  # accept the code of the previous and the next 30-second step as well, for clock drift
RECOVERY_CODE_COUNT = 10

_USERNAME = re.compile(r"[a-z0-9][a-z0-9_.-]{1,63}")
_WORKSPACE_ID = re.compile(r"[a-z0-9_]{1,48}")
_SCRYPT_PARAMS = {"n": 2**17, "r": 8, "p": 1}
_SCRYPT_MAXMEM = 256 * 1024 * 1024
_DENYLIST_PATH = Path(__file__).resolve().parent / "common_passwords.txt"


_T = TypeVar("_T")


class PolicyIntegrityError(RuntimeError):
    """The access policy file was changed outside access.py, or its signing key is missing or wrong."""


@dataclass(frozen=True)
class SignInResult:
    ok: bool
    username: str = ""
    token: str = ""
    reason: str = ""
    retry_after_minutes: int = 0

    def describe(self) -> str:
        if self.ok:
            return "Signed in."
        if self.reason == "locked":
            return (
                f"Too many failed sign-ins for '{self.username}'. "
                f"Try again in about {self.retry_after_minutes} minutes."
            )
        if self.reason == "totp_required":
            return "Two-factor sign-in is on for this account: enter the code from your authenticator app, or a recovery code."
        if self.reason == "invalid_code":
            return "Sign-in failed: the authentication code is wrong or was already used."
        return "Sign-in failed: the account name or password is wrong."


# --- Password hashing -------------------------------------------------------

def _scrypt(password: str, salt: bytes, n: int, r: int, p: int, dklen: int) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=dklen, maxmem=_SCRYPT_MAXMEM
    )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    n, r, p = _SCRYPT_PARAMS["n"], _SCRYPT_PARAMS["r"], _SCRYPT_PARAMS["p"]
    digest = _scrypt(password, salt, n, r, p, 32)
    return f"scrypt${n}${r}${p}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    digest = _scrypt(password, bytes.fromhex(salt_hex), int(n), int(r), int(p), len(digest_hex) // 2)
    return hmac.compare_digest(digest.hex(), digest_hex)


def needs_rehash(stored: str) -> bool:
    """True when a stored hash uses older scrypt parameters and should be upgraded at the next sign-in."""
    try:
        _, n, r, p, _, _ = stored.split("$")
    except ValueError:
        return True
    return (int(n), int(r), int(p)) != (_SCRYPT_PARAMS["n"], _SCRYPT_PARAMS["r"], _SCRYPT_PARAMS["p"])


@lru_cache(maxsize=1)
def _timing_equalizer() -> str:
    """Checked against unknown usernames so sign-in timing does not reveal which accounts exist."""
    return hash_password("timing-equalizer-not-a-password")


@lru_cache(maxsize=1)
def _common_passwords() -> frozenset[str]:
    lines = _DENYLIST_PATH.read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip().lower() for line in lines if line.strip() and not line.startswith("#"))


def check_password_strength(password: str, username: str = "") -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Passwords must be at least {MIN_PASSWORD_LENGTH} characters.")
    lowered = password.lower()
    if lowered in _common_passwords():
        raise ValueError("That password is too common. Choose a less predictable one.")
    if username and username.lower() in lowered:
        raise ValueError("The password must not contain the account name.")


# --- Signing key, policy integrity, and session tokens ----------------------

def _signing_key(path: str | None = None) -> bytes:
    """The local signing key for tokens and the policy tag. Created with owner-only permissions on first use."""
    return load_or_create_key(path or settings.access_key_path)


def _policy_mac(users: dict[str, Any]) -> str:
    body = json.dumps(users, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(_signing_key(), b"policy4:" + body, hashlib.sha256).hexdigest()


def new_policy() -> dict[str, Any]:
    """The policy of a fresh install: no accounts."""
    return {"version": POLICY_VERSION, "users": {}}


def _read_policy_file(target: Path) -> dict[str, Any]:
    try:
        with open(target, encoding="utf-8") as handle:
            policy = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyIntegrityError(
            f"Access policy {target} could not be parsed. Access is refused until it is restored."
        ) from exc
    if not isinstance(policy, dict) or not isinstance(policy.get("users"), dict):
        raise PolicyIntegrityError(
            f"Access policy {target} is malformed. Access is refused until it is restored."
        )
    return policy


def _verified(policy: dict[str, Any], target: Path) -> dict[str, Any]:
    """Check the version, the tag and every account's role. Anything unexpected refuses access."""
    if policy.get("version") != POLICY_VERSION:
        raise PolicyIntegrityError(
            f"Access policy {target} was written by another version (found {policy.get('version', 1)!r}, need "
            f"{POLICY_VERSION}). It is not converted: move the file away and create the accounts again."
        )
    users = policy["users"]
    if not hmac.compare_digest(str(policy.get("integrity", "")), _policy_mac(users)):
        raise PolicyIntegrityError(f"Access policy {target} failed its integrity check. Access is refused until it is restored.")
    if any(not isinstance(info, dict) or info.get("role") not in ROLES for info in users.values()):
        raise PolicyIntegrityError(f"Access policy {target} has an account without a valid role. Access is refused.")
    return policy


def load_policy(path: str | None = None) -> dict[str, Any]:
    target = Path(path or settings.access_policy_path)
    if not target.is_file():
        return new_policy()
    return _verified(_read_policy_file(target), target)


def save_policy(policy: dict[str, Any], path: str | None = None) -> None:
    """Sign and atomically write a policy."""
    target = Path(path or settings.access_policy_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    users = policy.get("users", {})
    if any(info.get("role") not in ROLES for info in users.values()):
        raise ValueError(f"Every account needs a role: {', '.join(ROLES)}.")
    signed = {"version": POLICY_VERSION, "users": users, "integrity": _policy_mac(users)}
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".access-", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(signed, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)


_LOCKS_HELD = threading.local()


@contextlib.contextmanager
def _policy_lock(path: str | None = None):
    """Serialize read-modify-write cycles on the policy file across threads and processes. Re-entrant within a thread."""
    target = Path(path or settings.access_policy_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    held: set[str] = _LOCKS_HELD.__dict__.setdefault("paths", set())
    key = str(target.resolve())
    if fcntl is None or key in held:  # Windows has no flock; a held lock is re-entered
        yield
        return
    lock_path = target.with_name(target.name + ".lock")
    with open(lock_path, "a") as handle:
        os.chmod(lock_path, 0o600)
        fcntl.flock(handle, fcntl.LOCK_EX)
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
            fcntl.flock(handle, fcntl.LOCK_UN)


def _update(path: str | None, mutate: Callable[[dict[str, Any]], _T]) -> _T:
    """Load the policy, apply `mutate(policy)`, and save it, all under the policy lock."""
    with _policy_lock(path):
        policy = load_policy(path)
        result = mutate(policy)
        save_policy(policy, path)
        return result


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _token_mac(body: str) -> str:
    return _b64encode(hmac.new(_signing_key(), b"token:" + body.encode("ascii"), hashlib.sha256).digest())


def _token_version(user: dict[str, Any] | None) -> str:
    """Identifies one incarnation of an account. It changes when sessions are revoked or the name is reused."""
    if not user or not user.get("uid"):
        return ""
    return f"{user['uid']}.{int(user.get('token_version', 0))}"


def issue_token(username: str, now: float | None = None, path: str | None = None, signed_in: int | None = None) -> str:
    """A signed token that stops working after IDLE_TIMEOUT_SECONDS without being renewed, and TOKEN_TTL_SECONDS
    after the sign-in (`signed_in`, kept across renewals) however much it is used."""
    issued = int(now if now is not None else time.time())
    auth = issued if signed_in is None else signed_in
    try:
        user = load_policy(path)["users"].get(username)
        version = _token_version(user)
    except PolicyIntegrityError:
        version = ""
    expires = min(issued + IDLE_TIMEOUT_SECONDS, auth + TOKEN_TTL_SECONDS)
    payload = json.dumps(
        {"sub": username, "auth": auth, "exp": expires, "tv": version},
        separators=(",", ":"),
    )
    body = _b64encode(payload.encode("utf-8"))
    return f"{body}.{_token_mac(body)}"


def refresh_token(token: str, now: float | None = None, path: str | None = None) -> str:
    """A fresh token for a session still in use, or "" when the one given no longer verifies."""
    username = verify_token(token, now=now, path=path)
    if not username:
        return ""
    return issue_token(username, now=now, path=path, signed_in=signed_in_at(token))


def signed_in_at(token: str) -> int:
    """When the session of an already verified token began. A token that replaces it keeps this time."""
    return int(json.loads(_b64decode(token.split(".")[0]))["auth"])


def verify_token(token: str, now: float | None = None, path: str | None = None) -> str:
    """Return the account a valid, unexpired, unrevoked token was issued to, or "" for anything else.

    A token stops working when its account is deleted, recreated under the same name, or has its
    sessions revoked (a password reset does that).
    """
    try:
        body, signature = token.split(".")
        if not hmac.compare_digest(_token_mac(body), signature):
            return ""
        payload = json.loads(_b64decode(body))
        current = now if now is not None else time.time()
        int(payload["auth"])  # a token without its sign-in time predates the idle limit and is refused
        if int(payload["exp"]) <= current:
            return ""
        subject = str(payload["sub"])
        user = load_policy(path)["users"].get(subject)
        if user is None or str(payload.get("tv", "")) != _token_version(user):
            # An account deleted from the active policy stays deleted: no cross-policy fallback.
            return ""
        return subject
    except (ValueError, KeyError, TypeError, AttributeError, PolicyIntegrityError):
        return ""


# --- Accounts and sign-in ---------------------------------------------------

def authenticate(username: str, password: str, path: str | None = None) -> bool:
    user = load_policy(path)["users"].get(username.strip().lower())
    stored = user.get("password_hash", "") if user else ""
    if not stored:
        verify_password(password, _timing_equalizer())
        return False
    return verify_password(password, stored)


def sign_in(
    username: str,
    password: str,
    path: str | None = None,
    audit_path: str | None = None,
    code: str | None = None,
    code_prompt: Callable[[], str] | None = None,
) -> SignInResult:
    """Check a password (and the second factor, when the account has one), apply the lockout, issue a token.

    An enrolled account needs an authentication code or a recovery code. It is asked for only after the
    password verifies: with no `code`, `code_prompt()` supplies one (a CLI), else the result says
    "totp_required" and nothing is counted. A wrong code is a failed sign-in and counts toward the lockout.
    Failed attempts are written to the audit log; the lockout count is read back from it.
    """
    name = (username or "").strip().lower()[:64]
    if name:
        since = _lockout_since(name, audit_path)
        recent = count_events_since("sign_in_failed", name, since, path=audit_path)
        if recent >= LOCKOUT_MAX_FAILURES:
            audit_record("sign_in_blocked", workspace_id="", session_id="", data={"username": name},
                         subject=name, path=audit_path)
            return SignInResult(
                ok=False, username=name, reason="locked", retry_after_minutes=LOCKOUT_WINDOW_SECONDS // 60
            )

    if not name or not authenticate(name, password, path):
        audit_record("sign_in_failed", workspace_id="", session_id="", data={"username": name},
                     subject=name, path=audit_path)
        return SignInResult(ok=False, username=name, reason="invalid")

    user = load_policy(path)["users"][name]
    if user.get("totp"):  # enforced for as long as the enrolment exists, whatever the account's role is now
        supplied = code if code else (code_prompt() if code_prompt else "")
        if not supplied.strip():
            return SignInResult(ok=False, username=name, reason="totp_required")
        method, remaining = _consume_second_factor(name, supplied, path)
        if not method:
            audit_record("sign_in_failed", workspace_id="", session_id="",
                         data={"username": name, "stage": "second_factor"}, subject=name, path=audit_path)
            return SignInResult(ok=False, username=name, reason="invalid_code")
        if method == "recovery":
            audit_record("recovery_code_used", workspace_id="", session_id="",
                         data={"username": name, "remaining": remaining}, subject=name, path=audit_path)

    if needs_rehash(load_policy(path)["users"][name]["password_hash"]):
        def upgrade(policy: dict[str, Any]) -> None:
            policy["users"][name]["password_hash"] = hash_password(password)

        _update(path, upgrade)

    audit_record("sign_in_succeeded", workspace_id="", session_id="", data={"username": name},
                 subject=name, path=audit_path)
    return SignInResult(ok=True, username=name, token=issue_token(name, path=path))


# --- Two-factor sign-in (TOTP) ----------------------------------------------------------------

@dataclass(frozen=True)
class TotpEnrollment:
    secret: str
    uri: str


def _now() -> float:
    return time.time()


def _match_totp_step(secret: str, code: str) -> int | None:
    """The 30-second step a code belongs to, within the drift window, or None.

    pyotp's TOTP.verify() says only yes or no; replay protection needs the step, to refuse any step that is
    not newer than the last one accepted. Every step in the window is compared, so timing does not reveal
    which one matched.
    """
    totp = pyotp.TOTP(secret)
    current = int(_now() // totp.interval)
    supplied = code.encode("utf-8")
    matched: int | None = None
    for step in range(current - TOTP_WINDOW, current + TOTP_WINDOW + 1):
        if hmac.compare_digest(supplied, totp.generate_otp(step).encode("ascii")):
            matched = step
    return matched


def _totp_aad(name: str, user: dict[str, Any]) -> bytes:
    """Binds a sealed secret to its account, so it cannot be copied into another account's record."""
    return f"totp:{user.get('uid', '')}:{name}".encode("utf-8")


def _recovery_tag(code: str) -> str:
    cleaned = re.sub(r"[^0-9a-z]", "", code.lower())
    return hmac.new(_signing_key(), b"recovery:" + cleaned.encode("ascii", "ignore"), hashlib.sha256).hexdigest()


def _new_recovery_codes() -> list[str]:
    codes = []
    for _ in range(RECOVERY_CODE_COUNT):
        raw = secrets.token_hex(6)
        codes.append("-".join(raw[i:i + 4] for i in range(0, 12, 4)))
    return codes


def totp_enabled(username: str, path: str | None = None) -> bool:
    user = load_policy(path)["users"].get(username)
    return bool(user and user.get("totp"))


def recovery_codes_left(username: str, path: str | None = None) -> int:
    user = load_policy(path)["users"].get(username) or {}
    return len((user.get("totp") or {}).get("recovery", []))


def _consume_second_factor_in_policy(policy: dict[str, Any], name: str, code: str) -> tuple[str, int]:
    """Check a code and spend it inside an already-locked policy dict."""
    user = policy["users"][name]
    enrolment = user.get("totp")
    if not enrolment:
        raise ValueError("Two-factor sign-in is not on for this account.")
    cleaned = code.strip()
    try:
        secret = open_text(enrolment["secret"], _totp_aad(name, user), allow_plaintext=False)
    except InvalidTag:
        raise PolicyIntegrityError(
            f"The two-factor secret of '{name}' cannot be opened (the data key changed, or the policy was "
            "edited). Restore the data key from custody; an owner can reset the account's two-factor sign-in."
        ) from None
    step = _match_totp_step(secret, cleaned.replace(" ", ""))
    if step is not None and step > int(enrolment.get("last_step", 0)):
        enrolment["last_step"] = int(step)
        return "totp", len(enrolment.get("recovery", []))
    tag = _recovery_tag(cleaned)
    for stored in list(enrolment.get("recovery", [])):
        if hmac.compare_digest(stored, tag):
            enrolment["recovery"].remove(stored)
            return "recovery", len(enrolment["recovery"])
    return "", len(enrolment.get("recovery", []))


def _consume_second_factor(name: str, code: str, path: str | None) -> tuple[str, int]:
    """Check a code and spend it, all under the policy lock so two sign-ins cannot both use one code.

    A TOTP code is accepted once: its time step must be newer than the last accepted one. A recovery code
    is removed when used. Returns ("totp" | "recovery" | "", recovery codes left).
    """
    return _update(path, lambda policy: _consume_second_factor_in_policy(policy, name, code))


def _lockout_since(name: str, audit_path: str | None) -> datetime:
    """Failures count from the start of the window, or from the last `make recover` of the account if later."""
    since = datetime.now(UTC) - timedelta(seconds=LOCKOUT_WINDOW_SECONDS)
    cleared = last_event_time("lockout_cleared", name, path=audit_path)
    return max(since, cleared) if cleared else since


def _check_second_factor_lockout(name: str, audit_path: str | None = None) -> None:
    since = _lockout_since(name, audit_path)
    if count_events_since("sign_in_failed", name, since, path=audit_path) >= LOCKOUT_MAX_FAILURES:
        audit_record(
            "sign_in_blocked", workspace_id="", session_id="", data={"username": name}, subject=name, path=audit_path
        )
        raise PermissionError(
            f"Too many failed attempts. Try again in {LOCKOUT_WINDOW_SECONDS // 60} minutes."
        )


def begin_totp_enrollment(username: str, path: str | None = None, actor: str | None = None) -> TotpEnrollment:
    """Start two-factor enrolment for the signed-in administrator themselves.

    The secret is kept sealed as pending until confirm_totp_enrollment() sees a valid code from it, so a
    secret that was never loaded into an authenticator cannot lock the account out.
    """
    name = _normalize_username(username)
    if actor is None or _normalize_username(actor) != name:
        raise PermissionError("Two-factor sign-in is enrolled by the account itself, never on its behalf.")
    secret = pyotp.random_base32()

    def mutate(policy: dict[str, Any]) -> None:
        user = _existing(policy, name)
        if role_of(user) != "admin":
            raise PermissionError("Two-factor sign-in is for administrators.")
        if user.get("totp"):
            raise ValueError("Two-factor sign-in is already on. Turn it off first to enrol a new device.")
        user["totp_pending"] = seal_text(secret, _totp_aad(name, user))

    _update(path, mutate)
    _audit("totp_enrolment_started", name, {"username": name})
    return TotpEnrollment(secret, pyotp.TOTP(secret).provisioning_uri(name=name, issuer_name=TOTP_ISSUER))


def confirm_totp_enrollment(
    username: str, code: str, path: str | None = None, actor: str | None = None
) -> list[str]:
    """Turn two-factor sign-in on once a code from the pending secret checks out. Returns the recovery codes (shown once)."""
    name = _normalize_username(username)
    if actor is None or _normalize_username(actor) != name:
        raise PermissionError("Two-factor sign-in is enrolled by the account itself, never on its behalf.")
    codes = _new_recovery_codes()

    def mutate(policy: dict[str, Any]) -> None:
        user = _existing(policy, name)
        pending = user.get("totp_pending")
        if not pending:
            raise ValueError("No enrolment is in progress. Start one first.")
        try:
            secret = open_text(pending, _totp_aad(name, user), allow_plaintext=False)
        except InvalidTag:
            raise ValueError("The pending enrolment cannot be opened. Start it again.") from None
        step = _match_totp_step(secret, code.strip().replace(" ", ""))
        if step is None:
            raise ValueError("That code is not valid. Check the device clock and try again.")
        del user["totp_pending"]
        user["totp"] = {
            "secret": pending,
            "last_step": int(step),
            "recovery": [_recovery_tag(c) for c in codes],
            "enrolled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        # Invalidate pre-2FA session tokens so they cannot bypass two-factor sign-in.
        user["token_version"] = int(user.get("token_version", 0)) + 1

    _update(path, mutate)
    _audit("totp_enrolled", name, {"username": name, "recovery_codes": len(codes)})
    return codes


def regenerate_recovery_codes(
    username: str, code: str, path: str | None = None, actor: str | None = None, verified: bool = False
) -> list[str]:
    """Replace the account's recovery codes. Needs a current authentication code (a recovery code works too).

    `verified` is for a command that has just signed the account in with its second factor (the CLI): that
    code is already spent for this time step, and asking again would only force a 30-second wait.
    """
    name = _normalize_username(username)
    if actor is None or _normalize_username(actor) != name:
        raise PermissionError("Recovery codes are regenerated by the account itself.")
    if not verified:
        # An empty box is not a guess: refused without counting towards the lockout, as at sign-in.
        if not code.strip():
            raise ValueError("That code is not valid.")
        _check_second_factor_lockout(name)
    codes = _new_recovery_codes()

    def mutate(policy: dict[str, Any]) -> bool:
        user = _existing(policy, name)
        if not user.get("totp"):
            raise ValueError("Two-factor sign-in is not on for this account.")
        if not verified:
            method, _ = _consume_second_factor_in_policy(policy, name, code)
            if not method:
                return False
        user["totp"]["recovery"] = [_recovery_tag(c) for c in codes]
        return True

    if not _update(path, mutate):
        audit_record(
            "sign_in_failed", workspace_id="", session_id="", data={"username": name, "stage": "second_factor"}, subject=name
        )
        raise ValueError("That code is not valid.")
    _audit("recovery_codes_regenerated", name, {"username": name})
    return codes


def disable_totp(
    username: str,
    code: str | None = None,
    path: str | None = None,
    actor: str | None = None,
    verified: bool = False,
) -> None:
    """Turn two-factor sign-in off (`verified`: see regenerate_recovery_codes).

    The account turns it off for itself with a current code (or a recovery code). Anyone else is reset by an
    administrator, which also signs the account out everywhere; it is how a lost device is recovered from.
    """
    name = _normalize_username(username)
    if actor is None:
        raise PermissionError("Turning off two-factor sign-in needs a signed-in account.")
    who = _normalize_username(actor)
    if who == name and not verified:
        if not (code or "").strip():
            raise ValueError("Turning off two-factor sign-in needs a valid authentication or recovery code.")
        _check_second_factor_lockout(name)

    def mutate(policy: dict[str, Any]) -> bool:
        if who != name:
            if role_of(policy["users"].get(who)) != "admin":
                raise PermissionError("Only an administrator can reset another account's two-factor sign-in.")
            _authorize_change_in_policy(policy, who)
        user = _existing(policy, name)
        if not user.get("totp") and not user.get("totp_pending"):
            raise ValueError("Two-factor sign-in is not on for this account.")
        if who == name:
            if not user.get("totp"):
                raise ValueError("Two-factor sign-in is not on for this account.")
            if not verified:
                method, _ = _consume_second_factor_in_policy(policy, name, code or "")
                if not method:
                    return False
        user.pop("totp", None)
        user.pop("totp_pending", None)
        if who != name:
            user["token_version"] = int(user.get("token_version", 0)) + 1
        return True

    if not _update(path, mutate):
        audit_record(
            "sign_in_failed", workspace_id="", session_id="", data={"username": name, "stage": "second_factor"}, subject=name
        )
        raise ValueError("Turning off two-factor sign-in needs a valid authentication or recovery code.")
    _audit("totp_disabled" if who == name else "totp_reset", who, {"username": name})


RECOVERY_ACTOR = "local-recovery"


def recover_account(
    username: str,
    *,
    reset_totp: bool = False,
    new_password: str | None = None,
    path: str | None = None,
) -> dict[str, Any]:
    """Break-glass for a locked-out account, run by whoever operates this machine (`make recover`).

    It authenticates no one on purpose: the access key that signs the policy is readable only by the OS user running
    this, so anyone who can call it could already rewrite the policy by hand. What it adds is a supported, audited
    way to do that, instead of a hand-edit or a stale policy backup (which resurrects deleted accounts and revoked
    sessions). It resets the second factor and/or sets a new password, and always signs the account out. It is
    reachable from the command line only, never from the UI, and LOCAL_RECOVERY=off disables it.
    """
    if not settings.local_recovery:
        raise PermissionError("Local recovery is switched off (LOCAL_RECOVERY=off).")
    name = _normalize_username(username)
    if not reset_totp and new_password is None:
        raise ValueError("Choose what to recover: the second factor, the password, or both.")
    if new_password is not None:
        check_password_strength(new_password, name)

    def mutate(policy: dict[str, Any]) -> bool:
        user = _existing(policy, name)
        had_totp = bool(user.get("totp") or user.get("totp_pending"))
        if reset_totp:
            user.pop("totp", None)
            user.pop("totp_pending", None)
        if new_password is not None:
            user["password_hash"] = hash_password(new_password)
        user["token_version"] = int(user.get("token_version", 0)) + 1
        return had_totp

    had_totp = _update(path, mutate)
    try:
        operator = getpass.getuser()
    except Exception:
        operator = "unknown"
    audit_record("lockout_cleared", workspace_id="", session_id="", data={"username": name}, subject=name)
    _audit("account_recovered_local", RECOVERY_ACTOR, {
        "username": name, "totp_reset": bool(reset_totp and had_totp), "password_reset": new_password is not None,
        "os_user": operator,
    })
    return {"username": name, "totp_reset": bool(reset_totp and had_totp), "password_reset": new_password is not None}


def prompt_second_factor() -> str:
    """Ask for an authentication or recovery code on a terminal."""
    return getpass.getpass("Authentication code (or a recovery code): ")


def authorize(username: str, workspace_id: str, permission: str, path: str | None = None) -> bool:
    if permission not in PERMISSIONS:
        raise ValueError(f"Unknown permission: {permission}")
    if not username or not _WORKSPACE_ID.fullmatch(workspace_id or ""):
        return False
    user = load_policy(path)["users"].get(username)
    return permission in ROLE_PERMISSIONS.get(role_of(user) or "", ())


def role_of(user: dict[str, Any] | None) -> str | None:
    role = (user or {}).get("role")
    return role if role in ROLE_PERMISSIONS else None


def is_admin(username: str, path: str | None = None) -> bool:
    user = load_policy(path)["users"].get(username) if username else None
    return role_of(user) == "admin"


def has_admin(path: str | None = None) -> bool:
    """True once at least one administrator account exists."""
    return any(role_of(info) == "admin" for info in load_policy(path)["users"].values())


def needs_totp_enrolment(username: str, path: str | None = None) -> bool:
    """True for an administrator who must set up two-factor sign-in before acting as one."""
    return settings.admin_totp_required and is_admin(username, path) and not totp_enabled(username, path)


def require_admin(actor: str, path: str | None = None) -> str:
    """Raise PermissionError unless `actor` is an administrator with two-factor sign-in on. Returns the actor's name."""
    if not is_admin(actor, path):
        raise PermissionError(f"'{actor}' is not an administrator. Only administrators may change accounts and permissions.")
    if needs_totp_enrolment(actor, path):
        raise PermissionError(f"'{actor}' must set up two-factor sign-in first: make totp-enroll ADMIN={actor}")
    return actor


def _authorize_change(actor: str | None, path: str | None) -> str:
    """Admin gate for every mutating call. Entry points pass the signed-in actor; None means trusted in-process code."""
    if actor is None:
        return "system"
    return require_admin(actor, path)


def _authorize_change_in_policy(policy: dict[str, Any], actor: str | None) -> str:
    """Re-verify admin + TOTP inside the policy lock to close TOCTOU windows."""
    if actor is None:
        return "system"
    user = policy["users"].get(actor)
    if role_of(user) != "admin":
        raise PermissionError(f"'{actor}' is not an administrator. Only administrators may change accounts and permissions.")
    if settings.admin_totp_required and not (user and user.get("totp")):
        raise PermissionError(f"'{actor}' must set up two-factor sign-in first: make totp-enroll ADMIN={actor}")
    return actor


def _audit(event: str, actor: str, data: dict[str, Any], workspace_id: str = "") -> None:
    audit_record(event, workspace_id=workspace_id, session_id="", data={"actor": actor, **data})


def get_user_clearance(username: str, path: str | None = None) -> str:
    """The highest document level the account's role reads; "public" for anyone unknown."""
    user = load_policy(path)["users"].get(username) if username else None
    return ROLE_CLEARANCE.get(role_of(user) or "", DEFAULT_CLEARANCE)


def account_id(username: str, path: str | None = None) -> str:
    """The permanent id of one account, or "" for none. A recreated account of the same name gets another."""
    return str((load_policy(path)["users"].get(username) or {}).get("uid", ""))


def owns_conversation(username: str, values: dict[str, Any], path: str | None = None) -> bool:
    """True when a saved conversation is this account's own and its role still reads what the conversation read.
    A conversation that records no account id is shown to nobody."""
    uid = account_id(username, path)
    return bool(uid) and values.get("principal") == username and values.get("principal_uid") == uid and clearance_covers(
        get_user_clearance(username, path), str(values.get("principal_clearance", "")))


def allowed_clearances(user_clearance: str) -> list[str]:
    """Return list of clearance levels a user with user_clearance is authorized to view.

    There are two levels, and secret includes public.
    """
    clean = user_clearance.strip().lower() if user_clearance else DEFAULT_CLEARANCE
    if clean not in CLEARANCE_LEVELS:
        clean = DEFAULT_CLEARANCE
    idx = CLEARANCE_LEVELS.index(clean)
    return list(CLEARANCE_LEVELS[:idx + 1])


def clearance_covers(reviewer_clearance: str, required_clearance: str) -> bool:
    """True when a reviewer's clearance is at least the clearance of the material under review."""
    return required_clearance in allowed_clearances(reviewer_clearance)


def _normalize_username(raw: str) -> str:
    name = raw.strip().lower()
    if not _USERNAME.fullmatch(name):
        raise ValueError("Usernames are 2-64 characters: lowercase letters, digits, '.', '-', '_'.")
    return name


def _existing(policy: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in policy["users"]:
        raise ValueError(f"User '{name}' does not exist.")
    user: dict[str, Any] = policy["users"][name]
    return user


def _normalize_role(role: str) -> str:
    clean = role.strip().lower()
    if clean not in ROLES:
        raise ValueError(f"Unknown role '{role}'. Choose from {', '.join(ROLES)}.")
    return clean


def _keep_an_admin(policy: dict[str, Any], name: str, new_role: str | None) -> None:
    """The last administrator is neither demoted nor deleted: nobody could manage accounts or review after that."""
    admins = [n for n, info in policy["users"].items() if role_of(info) == "admin"]
    if admins == [name] and new_role != "admin":
        raise ValueError("Cannot remove the last administrator.")


def add_user(
    username: str,
    password: str,
    admin: bool = False,
    path: str | None = None,
    actor: str | None = None,
) -> str:
    """Create an account, an employee unless `admin`, and return its role."""
    name = _normalize_username(username)
    check_password_strength(password, name)
    role = "admin" if admin else "employee"
    who = _authorize_change(actor, path)

    def mutate(policy: dict[str, Any]) -> None:
        _authorize_change_in_policy(policy, actor)
        if name in policy["users"]:
            raise ValueError(
                f"User '{name}' already exists. To reset the password, run: make set-password ACCOUNT={name}"
            )
        policy["users"][name] = {
            "password_hash": hash_password(password),
            "role": role,
            "uid": secrets.token_hex(8),
            "token_version": 0,
        }

    _update(path, mutate)
    _audit("user_created", who, {"username": name, "role": role})
    return role


def set_password(username: str, password: str, path: str | None = None, actor: str | None = None) -> None:
    """Set or reset an account's password. The role is kept; open sessions are revoked."""
    name = _normalize_username(username)
    check_password_strength(password, name)
    who = _authorize_change(actor, path)

    def mutate(policy: dict[str, Any]) -> None:
        _authorize_change_in_policy(policy, actor)
        user = _existing(policy, name)
        user["password_hash"] = hash_password(password)
        user["token_version"] = int(user.get("token_version", 0)) + 1

    _update(path, mutate)
    _audit("password_changed", who, {"username": name})


def revoke_sessions(username: str, path: str | None = None, actor: str | None = None) -> None:
    """Invalidate every session token issued to an account."""
    name = _normalize_username(username)
    self_revoke = actor is not None and _normalize_username(actor) == name
    who = name if self_revoke else _authorize_change(actor, path)

    def mutate(policy: dict[str, Any]) -> None:
        if not self_revoke:
            _authorize_change_in_policy(policy, actor)
        user = _existing(policy, name)
        user["token_version"] = int(user.get("token_version", 0)) + 1

    _update(path, mutate)
    _audit("sessions_revoked", who, {"username": name})


def set_role(username: str, role: str, path: str | None = None, actor: str | None = None) -> None:
    """Make an account an administrator or an employee. A change signs the account out."""
    name = _normalize_username(username)
    clean = _normalize_role(role)
    who = _authorize_change(actor, path)

    def mutate(policy: dict[str, Any]) -> str | None:
        _authorize_change_in_policy(policy, actor)
        user = _existing(policy, name)
        _keep_an_admin(policy, name, clean)
        previous = role_of(user)
        if previous != clean:
            user["role"] = clean
            user["token_version"] = int(user.get("token_version", 0)) + 1
        return previous

    previous = _update(path, mutate)
    _audit("role_changed", who, {"username": name, "from": previous, "to": clean})


def delete_user(username: str, path: str | None = None, actor: str | None = None) -> int | None:
    """Permanently delete a user account and its conversations. The last administrator stays.

    Returns how many conversations were removed, or None when they could not be."""
    name = _normalize_username(username)
    who = _authorize_change(actor, path)

    def mutate(policy: dict[str, Any]) -> None:
        _authorize_change_in_policy(policy, actor)
        _existing(policy, name)
        _keep_an_admin(policy, name, None)
        del policy["users"][name]

    _update(path, mutate)
    removed = _delete_conversations({name})
    _audit("user_deleted", who, {"username": name, "conversations_removed": removed})
    return removed


def reset_users(path: str | None = None, actor: str | None = None) -> int | None:
    """Permanently delete all user accounts and their conversations. Returns as delete_user does."""
    who = _authorize_change(actor, path)

    def mutate(policy: dict[str, Any]) -> set[str]:
        _authorize_change_in_policy(policy, actor)
        names = set(policy["users"])
        policy["users"] = {}
        return names

    names = _update(path, mutate)
    removed = _delete_conversations(names)
    _audit("users_reset", who, {"removed": len(names), "conversations_removed": removed})
    return removed


def _delete_conversations(names: set[str]) -> int | None:
    """A deleted account's questions and answers are not kept. The audit log keeps its records.

    The account is already gone when this runs, so a failure is reported, not raised: owns_conversation() hides
    what stays, and retention removes it."""
    from rag_lab.storage.checkpointer import delete_threads_of

    try:
        return delete_threads_of(names)
    except Exception as exc:
        print(f"Warning: conversations could not be removed ({exc}). They are hidden, and retention removes them.",
              file=sys.stderr)
        return None


def list_users(path: str | None = None) -> list[dict[str, Any]]:
    return [
        {"username": name, "role": role_of(info), "admin": role_of(info) == "admin", "totp": bool(info.get("totp"))}
        for name, info in sorted(load_policy(path)["users"].items())
    ]


def authenticate_admin(
    account: str,
    password: str | None = None,
    path: str | None = None,
    audit_path: str | None = None,
) -> str:
    """Sign an administrator in (prompting for the password when none is given). Returns the account name."""
    secret = password if password is not None else getpass.getpass(f"Password for admin account '{account}': ")
    result = sign_in(account, secret, path, audit_path, code_prompt=prompt_second_factor)
    if not result.ok:
        raise PermissionError(f"{result.describe()} Administrator sign-in refused.")
    if not is_admin(result.username, path):
        raise PermissionError(f"'{result.username}' is not an administrator. Only administrators may change accounts and permissions.")
    return result.username


def _prompt_new_password(username: str) -> str:
    print(f"Choose a password for '{username.strip().lower()}' (at least {MIN_PASSWORD_LENGTH} characters).")
    first = getpass.getpass("New password: ")
    second = getpass.getpass("Repeat password: ")
    if first != second:
        raise ValueError("Passwords do not match.")
    return first


def build_parser() -> argparse.ArgumentParser:
    signer_parent = argparse.ArgumentParser(add_help=False)
    signer_parent.add_argument("--as", dest="signer", default=argparse.SUPPRESS, metavar="ADMIN",
                               help="Administrator performing the change (prompts for the password).")

    parser = argparse.ArgumentParser(description="Manage local accounts. Changes need an administrator sign-in (--as).")
    parser.add_argument("--as", dest="signer", default=None, metavar="ADMIN",
                        help="Administrator performing the change (prompts for the password). "
                             "Not needed to create the first administrator.")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add-user", parents=[signer_parent], help="Create an account (prompts for a password)")
    add.add_argument("username")
    add.add_argument("--admin", action="store_true", help="Make the new account an administrator (default: employee)")

    role_p = sub.add_parser("set-role", parents=[signer_parent], help="Make an account an administrator or an employee")
    role_p.add_argument("username")
    role_p.add_argument("role", choices=ROLES)

    sub.add_parser("totp-enroll", parents=[signer_parent],
                   help="Turn on two-factor sign-in for the --as account itself (administrators)")
    sub.add_parser("totp-recovery", parents=[signer_parent],
                   help="Replace your recovery codes (needs a current authentication code)")
    totp_off = sub.add_parser("totp-disable", parents=[signer_parent],
                              help="Turn off two-factor sign-in: your own (needs a code), or another account's")
    totp_off.add_argument("username", nargs="?", help="Account to reset (default: the --as account)")

    rec = sub.add_parser(
        "recover",
        help="Break-glass at this machine for a locked-out account (no sign-in): reset its second factor and/or password",
    )
    rec.add_argument("username")
    rec.add_argument("--totp", action="store_true", help="Turn off the account's two-factor sign-in")
    rec.add_argument("--password", action="store_true", help="Set a new password (prompts)")

    reset = sub.add_parser("set-password", parents=[signer_parent], help="Set or reset an account's password (prompts)")
    reset.add_argument("username")

    kill = sub.add_parser("revoke-sessions", parents=[signer_parent], help="Sign an account out everywhere")
    kill.add_argument("username")

    del_user = sub.add_parser("delete-user", parents=[signer_parent], help="Delete a user account")
    del_user.add_argument("username")
    del_user.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")

    reset_all = sub.add_parser("reset-users", parents=[signer_parent], help="Delete all user accounts")
    reset_all.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")

    sub.add_parser("list", help="Show accounts and roles (never password hashes)")
    return parser


def _confirm(prompt: str) -> bool:
    return input(prompt).strip().lower() in ("y", "yes")


def _resolve_actor(args: argparse.Namespace) -> str | None:
    """Sign the acting administrator in. The first administrator can be created without one."""
    if args.command in ("list", "recover"):  # recover authenticates no one: it is run at the machine
        return None
    if not has_admin() and args.command == "add-user" and args.admin:
        return None
    if not args.signer:
        raise PermissionError(
            "Changing accounts needs an administrator. Re-run with --as <admin account> "
            "(make targets: ADMIN=<account>). The first administrator can be created without one."
        )
    return authenticate_admin(args.signer)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        actor = _resolve_actor(args)
        if args.command == "add-user":
            password = _prompt_new_password(args.username)
            role = add_user(args.username, password, admin=args.admin, actor=actor)
            print(f"Created {role} '{args.username.lower()}'.")
        elif args.command == "recover":
            _recover(args)
        elif args.command == "totp-enroll":
            _totp_enroll(actor)
        elif args.command == "totp-recovery":
            _print_recovery_codes(regenerate_recovery_codes(actor or "", "", actor=actor, verified=True))
        elif args.command == "totp-disable":
            target = args.username or actor or ""
            own = target.strip().lower() == (actor or "")
            disable_totp(target, None, actor=actor, verified=own)  # --as just signed in with the code
            print(f"Two-factor sign-in is off for '{target.lower()}'." + ("" if own else " Their sessions were revoked."))
        elif args.command == "set-role":
            set_role(args.username, args.role, actor=actor)
            print(f"'{args.username.lower()}' is now an {args.role}.")
        elif args.command == "set-password":
            set_password(args.username, _prompt_new_password(args.username), actor=actor)
            print(f"Password updated for '{args.username.lower()}'. Open sessions were signed out.")
        elif args.command == "revoke-sessions":
            revoke_sessions(args.username, actor=actor)
            print(f"All sessions for '{args.username.lower()}' were revoked.")
        elif args.command == "delete-user":
            if not args.yes and not _confirm(f"Delete user '{args.username}' and their conversations? [y/N]: "):
                print("Deletion cancelled.")
                return 0
            delete_user(args.username, actor=actor)
            print(f"Deleted user '{args.username.lower()}'.")
        elif args.command == "reset-users":
            if not args.yes and not _confirm("Delete ALL user accounts and their conversations? [y/N]: "):
                print("Reset cancelled.")
                return 0
            reset_users(actor=actor)
            print("All user accounts have been reset. Create a new administrator with: make add-user ACCOUNT=<name> ADMIN=1")
        else:
            for user in list_users():
                print(f"{user['username']} {user['role']}{' 2fa' if user['totp'] else ''}")
    except (ValueError, PolicyIntegrityError, PermissionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _print_recovery_codes(codes: list[str]) -> None:
    print("Recovery codes (each works once; keep them somewhere safe, they are not shown again):")
    for code in codes:
        print(f"  {code}")


def _recover(args: argparse.Namespace) -> None:
    if not settings.local_recovery:
        raise PermissionError("Local recovery is switched off (LOCAL_RECOVERY=off).")
    if not sys.stdin.isatty():
        raise PermissionError("Recovery asks for a confirmation (and a new password) on a terminal. Run it from one, on this machine.")
    if not (args.totp or args.password):
        raise ValueError("Choose what to recover: --totp (make recover RESET_TOTP=1), --password (RESET_PASSWORD=1), or both.")
    name = _normalize_username(args.username)
    _existing(load_policy(), name)
    wanted = " and ".join(part for part, on in (("turn off two-factor sign-in", args.totp), ("set a new password", args.password)) if on)
    print(f"This will {wanted} for '{name}' and sign them out everywhere. It needs no sign-in: it is for an account that "
          "cannot sign in, run by whoever operates this machine. The change is written to the audit log.")
    if input(f"Type the account name ({name}) to confirm: ").strip().lower() != name:
        print("Not confirmed. Nothing was changed.")
        return
    password = _prompt_new_password(name) if args.password else None
    result = recover_account(name, reset_totp=args.totp, new_password=password)
    done = [what for what, on in (("two-factor sign-in is off", result["totp_reset"]), ("the password was set", result["password_reset"])) if on]
    print(f"Recovered '{name}': {', '.join(done) or 'two-factor sign-in was already off'}; their sessions were revoked.")
    print("If they were just locked out by failed sign-ins, the lockout ends on its own within 15 minutes.")


def _totp_enroll(actor: str | None) -> None:
    if not actor:
        raise PermissionError("Sign in as the account to protect: --as <account> (make targets: ADMIN=<account>).")
    enrolment = begin_totp_enrollment(actor, actor=actor)
    print(f"Add this account to your authenticator app, then enter a code from it.\n  Secret: {enrolment.secret}\n  URI:    {enrolment.uri}")
    codes = confirm_totp_enrollment(actor, input("Code from the app: "), actor=actor)
    print(f"Two-factor sign-in is now on for '{actor}'.")
    _print_recovery_codes(codes)


if __name__ == "__main__":
    sys.exit(main())
