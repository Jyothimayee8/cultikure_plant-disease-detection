"""
utils/helpers.py — CultiKure Shared Utilities
===============================================
Centralises filename validation, upload cleanup, URL safety checks,
and the SVG placeholder generator so app.py stays lean.
"""

import os
import time
import uuid
import hashlib
import logging
from urllib.parse import urlparse

from werkzeug.utils import secure_filename

logger = logging.getLogger(__name__)


# ── Allowed image extensions (lower-case, no dot) ────────────────────────────
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "avif"}


def allowed_file(filename: str) -> bool:
    """Return True only if the filename has a whitelisted extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def make_unique_filename(original: str) -> str:
    """
    Build a safe, collision-proof upload filename.
    Original name is sanitised with secure_filename then prefixed with a UUID.
    E.g.  'My Plant (copy).JPG'  →  'a3f1c2d4_my_plant_copy.jpg'
    """
    safe = secure_filename(original)
    if not safe:
        safe = "upload"
    name, ext = os.path.splitext(safe)
    return f"{uuid.uuid4().hex[:8]}_{name.lower()}{ext.lower()}"


def cleanup_uploads(upload_folder: str, max_age_seconds: int, max_files: int) -> int:
    """
    Remove files from upload_folder that are older than max_age_seconds.
    If the total file count still exceeds max_files, remove the oldest ones.
    Returns the number of files deleted.
    """
    deleted = 0
    now = time.time()

    try:
        entries = [
            (os.path.join(upload_folder, f), os.path.getmtime(os.path.join(upload_folder, f)))
            for f in os.listdir(upload_folder)
            if os.path.isfile(os.path.join(upload_folder, f))
        ]
    except OSError as exc:
        logger.warning("cleanup_uploads: could not list %s — %s", upload_folder, exc)
        return 0

    # 1. Remove by age
    for path, mtime in entries:
        if now - mtime > max_age_seconds:
            try:
                os.remove(path)
                deleted += 1
            except OSError as exc:
                logger.warning("cleanup_uploads: could not delete %s — %s", path, exc)

    # 2. Remove oldest until under max_files
    remaining = sorted(
        [p for p, _ in entries if os.path.exists(p)],
        key=lambda p: os.path.getmtime(p),
    )
    while len(remaining) > max_files:
        oldest = remaining.pop(0)
        try:
            os.remove(oldest)
            deleted += 1
        except OSError as exc:
            logger.warning("cleanup_uploads: could not delete %s — %s", oldest, exc)

    if deleted:
        logger.info("cleanup_uploads: removed %d file(s) from %s", deleted, upload_folder)
    return deleted


# ── SSRF / URL safety ────────────────────────────────────────────────────────
_BLOCKED_HOSTS = {
    "localhost", "127.0.0.1", "0.0.0.0", "::1",
    "169.254.169.254",   # AWS/GCP metadata service
    "metadata.google.internal",
}
_ALLOWED_SCHEMES = {"https"}   # HTTP disabled — require TLS


def is_safe_url(url: str) -> bool:
    """
    Return True only when a URL is safe to proxy.
    Blocks:
    - Non-HTTPS schemes
    - Private / loopback hosts (SSRF prevention)
    - Empty or malformed URLs
    """
    if not url or not isinstance(url, str):
        return False
    try:
        parsed = urlparse(url)
    except Exception:
        return False

    if parsed.scheme not in _ALLOWED_SCHEMES:
        return False

    host = (parsed.hostname or "").lower().strip(".")
    if not host:
        return False
    if host in _BLOCKED_HOSTS:
        return False
    # Block RFC-1918 ranges by prefix (simple heuristic; use ipaddress for strict)
    if host.startswith("10.") or host.startswith("192.168.") or host.startswith("172."):
        return False

    return True


# ── SVG placeholder ───────────────────────────────────────────────────────────
def placeholder_svg(label: str) -> bytes:
    """Return a tiny SVG image as bytes, used when a product image fails to load."""
    short = (label[:26] + "…") if len(label) > 26 else label
    safe  = (
        short.replace("&", "&amp;")
             .replace("<", "&lt;")
             .replace(">", "&gt;")
             .replace('"', "&quot;")
    )
    words, lines, cur = safe.split(), [], ""
    for word in words:
        if len(cur) + len(word) + 1 > 18 and cur:
            lines.append(cur.strip())
            cur = word
        else:
            cur = (cur + " " + word).strip()
    if cur:
        lines.append(cur)

    text_els = "".join(
        f'<text x="55" y="{82 + i * 15}" text-anchor="middle" '
        f'font-size="10" fill="#2d6a4f" font-family="sans-serif">{ln}</text>'
        for i, ln in enumerate(lines[:4])
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="110" height="140" viewBox="0 0 110 140">'
        '<rect width="110" height="140" rx="12" fill="#e8f5e9"/>'
        '<text x="55" y="52" text-anchor="middle" font-size="36" font-family="sans-serif">🌿</text>'
        f"{text_els}"
        "</svg>"
    )
    return svg.encode()


def cache_key(url: str) -> str:
    """MD5 hex digest of a URL — used as proxy cache key."""
    return hashlib.md5(url.encode()).hexdigest()
