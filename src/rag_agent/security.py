"""Upload sanitization, magic-byte validation, and path-containment guards."""

import hashlib
from pathlib import Path

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".md", ".txt", ".csv"})


class SecurityValidationError(ValueError):
    """Raised when an uploaded file or path violates security constraints."""


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest for content-addressed deduplication."""
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Strip directory components and reject empty or traversal-only names."""
    cleaned = Path(filename.strip()).name
    if not cleaned or cleaned in {".", ".."}:
        raise SecurityValidationError("Invalid or empty filename.")
    return cleaned


def validate_upload_bytes(
    filename: str,
    data: bytes,
    *,
    max_mb: int = 50,
) -> str:
    """Validate filename extension, payload size, and magic bytes."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise SecurityValidationError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )

    max_bytes = max_mb * 1024 * 1024
    if len(data) == 0 or len(data) > max_bytes:
        raise SecurityValidationError(
            f"File size ({len(data)} bytes) must be between 1 byte and {max_mb} MB."
        )

    if ext == ".pdf" and not data.startswith(b"%PDF-"):
        raise SecurityValidationError("Invalid PDF magic bytes.")
    if ext == ".docx" and not data.startswith(b"PK\x03\x04"):
        raise SecurityValidationError("Invalid DOCX magic bytes.")
    if ext in {".md", ".txt", ".csv"}:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SecurityValidationError(
                f"Text file '{safe_name}' is not valid UTF-8."
            ) from exc

    return safe_name


def resolve_safe_path(base_dir: Path, relative_or_name: str) -> Path:
    """Resolve a path and verify it stays strictly inside base_dir."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / relative_or_name).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise SecurityValidationError(
            f"Path '{relative_or_name}' resolves outside allowed directory."
        )
    return candidate
