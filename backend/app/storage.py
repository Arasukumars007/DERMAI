"""
Persistent Private Image Storage Abstraction for DermAI.

Supports:
- Private Supabase Storage bucket (`STORAGE_BACKEND=supabase`, mandatory in APP_ENV=production)
- Local filesystem (`STORAGE_BACKEND=local`, non-production development and tests only)

Security Guarantees:
- Production strictly refuses ephemeral local-only image storage fallback.
- Supabase Storage uploads and downloads use strictly HTTPS and private authenticated
  endpoints (/storage/v1/object/authenticated/...); public bucket URLs are never used.
- Service role keys are never logged, printed, or returned in API responses.
- All file downloads continue to pass through FastAPI's authenticated /uploads/{filename}
  endpoint with ownership and role-based access enforcement.
"""

import logging
import os
import re
from pathlib import Path
from typing import Iterable
from urllib.parse import quote, urlparse

import requests
from fastapi import HTTPException
from fastapi.responses import FileResponse, StreamingResponse

logger = logging.getLogger("dermai.storage")

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIME_BY_EXTENSION = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
DEFAULT_BUCKET_NAME = "dermai-uploads"
STORAGE_TIMEOUT_SECONDS = int(os.getenv("SUPABASE_STORAGE_TIMEOUT", "30"))
MAX_OBJECT_BYTES = 10 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024

_http_session: requests.Session | None = None


def _get_session() -> requests.Session:
    global _http_session
    if _http_session is None:
        _http_session = requests.Session()
    return _http_session


def _is_production() -> bool:
    return os.getenv("APP_ENV", "development").strip().lower() == "production"


def get_storage_backend() -> str:
    explicit = os.getenv("STORAGE_BACKEND", "").strip().lower()
    if explicit:
        return explicit
    return "supabase" if _is_production() else "local"


def _get_supabase_config() -> tuple[str, str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    bucket = (os.getenv("SUPABASE_STORAGE_BUCKET", DEFAULT_BUCKET_NAME) or DEFAULT_BUCKET_NAME).strip()

    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise RuntimeError("SUPABASE_URL must be a valid HTTPS URL (e.g. https://<project>.supabase.co).")
    if not key or "replace-with" in key.lower() or "placeholder" in key.lower():
        raise RuntimeError("SUPABASE_SERVICE_ROLE_KEY is required for private Supabase Storage.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,62}", bucket):
        raise RuntimeError("SUPABASE_STORAGE_BUCKET contains invalid characters.")

    return url, key, bucket


def validate_storage_configuration() -> None:
    """
    Validates storage backend settings at startup so production never boots
    silently on ephemeral container storage.
    """
    is_prod = _is_production()
    backend = get_storage_backend()

    if backend not in {"local", "supabase"}:
        raise RuntimeError(f"Unsupported STORAGE_BACKEND '{backend}'. Expected 'supabase' or 'local'.")

    if is_prod and backend != "supabase":
        raise RuntimeError(
            "Production requires private external object storage (STORAGE_BACKEND=supabase). "
            "Refusing ephemeral local upload directory."
        )

    if backend == "supabase":
        _get_supabase_config()


def sanitize_filename(filename: str) -> str:
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or filename in {".", ".."}
    ):
        raise HTTPException(status_code=404, detail="Image not found")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Image not found")
    return filename


def _infer_content_type(filename: str, content_type: str | None = None) -> str:
    if content_type:
        return content_type
    ext = Path(filename).suffix.lower()
    return MIME_BY_EXTENSION.get(ext, "application/octet-stream")


def _is_jwt_key(key: str) -> bool:
    """Returns True only for legacy JWT keys (eyJ...); opaque sb_secret_ keys are not JWTs."""
    return key.startswith("eyJ") and key.count(".") == 2


def _supabase_headers(key: str, content_type: str | None = None, upsert: bool = False) -> dict[str, str]:
    headers = {
        "apikey": key,
    }
    if _is_jwt_key(key):
        headers["Authorization"] = f"Bearer {key}"
    if content_type:
        headers["Content-Type"] = content_type
    if upsert:
        headers["x-upsert"] = "true"
    return headers


def save_file_from_path(local_path: Path, filename: str, content_type: str | None = None) -> None:
    """Uploads an artifact generated on disk into the configured storage backend."""
    clean_name = sanitize_filename(filename)
    backend = get_storage_backend()

    if backend == "local":
        return  # Files are already written directly inside UPLOAD_DIR in local mode

    if not local_path.is_file():
        raise HTTPException(status_code=500, detail="Generated image artifact is missing.")

    file_size = local_path.stat().st_size
    if file_size <= 0 or file_size > MAX_OBJECT_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image artifact '{clean_name}' ({file_size} bytes) exceeds the 10 MB storage bucket limit.",
        )

    base_url, service_key, bucket = _get_supabase_config()
    endpoint = f"{base_url}/storage/v1/object/{quote(bucket, safe='')}/{quote(clean_name, safe='')}"
    mime = _infer_content_type(clean_name, content_type)
    headers = _supabase_headers(service_key, content_type=mime, upsert=True)

    try:
        with open(local_path, "rb") as fh:
            with _get_session().post(
                endpoint,
                headers=headers,
                data=fh,
                timeout=STORAGE_TIMEOUT_SECONDS,
            ) as resp:
                status_code = resp.status_code
        if status_code not in (200, 201):
            logger.error("Supabase Storage upload failed for '%s': HTTP %s", clean_name, status_code)
            raise HTTPException(
                status_code=502,
                detail="Persistent cloud image storage upload failed. Please try again.",
            )
    except HTTPException:
        raise
    except requests.RequestException as exc:
        logger.error("Supabase Storage upload request error for '%s': %s", clean_name, type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Cloud image storage service is temporarily unreachable.",
        )


def delete_files(filenames: Iterable[str | None], upload_dir: Path | None = None) -> None:
    """Safely deletes one or more stored image artifacts without raising on missing files."""
    clean_names: list[str] = []
    seen: set[str] = set()
    for name in filenames:
        if not name or name in seen:
            continue
        try:
            clean = sanitize_filename(str(name))
            clean_names.append(clean)
            seen.add(clean)
        except HTTPException:
            continue

    if not clean_names:
        return

    backend = get_storage_backend()
    if backend == "local":
        base_dir = (upload_dir or Path(os.getenv("UPLOAD_DIR", "uploads"))).resolve()
        for fname in clean_names:
            try:
                target = (base_dir / fname).resolve()
                if target.parent == base_dir:
                    target.unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Local file cleanup warning for '%s': %s", fname, type(exc).__name__)
        return

    try:
        base_url, service_key, bucket = _get_supabase_config()
    except RuntimeError as exc:
        logger.warning("Skipping Supabase deletion due to incomplete config: %s", exc)
        return

    endpoint = f"{base_url}/storage/v1/object/{quote(bucket, safe='')}"
    headers = _supabase_headers(service_key, content_type="application/json")
    try:
        resp = _get_session().delete(
            endpoint,
            headers=headers,
            json={"prefixes": clean_names},
            timeout=STORAGE_TIMEOUT_SECONDS,
        )
        if resp.status_code not in (200, 204, 404):
            logger.warning("Supabase Storage batch delete returned HTTP %s", resp.status_code)
    except requests.RequestException as exc:
        logger.warning("Supabase Storage cleanup request error: %s", type(exc).__name__)


def read_bytes(filename: str, upload_dir: Path | None = None) -> bytes | None:
    """Fetches raw image bytes (used for on-demand backend processing such as legacy IQA)."""
    clean_name = sanitize_filename(filename)
    backend = get_storage_backend()

    if backend == "local":
        base_dir = (upload_dir or Path(os.getenv("UPLOAD_DIR", "uploads"))).resolve()
        target = (base_dir / clean_name).resolve()
        if target.parent == base_dir and target.is_file():
            return target.read_bytes()
        return None

    base_url, service_key, bucket = _get_supabase_config()
    endpoint = f"{base_url}/storage/v1/object/authenticated/{quote(bucket, safe='')}/{quote(clean_name, safe='')}"
    headers = _supabase_headers(service_key)

    try:
        resp = _get_session().get(
            endpoint,
            headers=headers,
            stream=True,
            timeout=STORAGE_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        logger.error("Supabase Storage read error for '%s': %s", clean_name, type(exc).__name__)
        return None

    try:
        if resp.status_code == 404 or resp.status_code == 400:
            return None
        if resp.status_code != 200:
            logger.error("Supabase Storage read failed for '%s': HTTP %s", clean_name, resp.status_code)
            return None
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    logger.error("Stored object '%s' exceeds maximum download limit.", clean_name)
                    return None
                chunks.append(chunk)
        return b"".join(chunks)
    finally:
        resp.close()


def stream_image_response(filename: str, upload_dir: Path | None = None):
    """
    Returns an authenticated image response with private security headers
    from either local disk or private Supabase Storage.
    """
    clean_name = sanitize_filename(filename)
    security_headers = {
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    }

    backend = get_storage_backend()
    if backend == "local":
        base_dir = (upload_dir or Path(os.getenv("UPLOAD_DIR", "uploads"))).resolve()
        image_path = (base_dir / clean_name).resolve()
        if image_path.parent != base_dir or not image_path.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(str(image_path), headers=security_headers)

    base_url, service_key, bucket = _get_supabase_config()
    endpoint = f"{base_url}/storage/v1/object/authenticated/{quote(bucket, safe='')}/{quote(clean_name, safe='')}"
    headers = _supabase_headers(service_key)

    try:
        resp = _get_session().get(
            endpoint,
            headers=headers,
            stream=True,
            timeout=STORAGE_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        logger.error("Supabase Storage stream error for '%s': %s", clean_name, type(exc).__name__)
        raise HTTPException(status_code=503, detail="Cloud image storage is temporarily unavailable.")

    if resp.status_code in (400, 404):
        resp.close()
        raise HTTPException(status_code=404, detail="Image not found")

    if resp.status_code != 200:
        status_code = resp.status_code
        resp.close()
        logger.error("Supabase Storage download failed for '%s': HTTP %s", clean_name, status_code)
        raise HTTPException(status_code=502, detail="Failed to retrieve stored image.")

    media_type = _infer_content_type(clean_name)

    def _iter_chunks():
        downloaded = 0
        try:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    downloaded += len(chunk)
                    if downloaded > MAX_DOWNLOAD_BYTES:
                        logger.error("Stored image '%s' exceeded streaming size cap.", clean_name)
                        break
                    yield chunk
        finally:
            resp.close()

    return StreamingResponse(_iter_chunks(), media_type=media_type, headers=security_headers)


def get_storage_info(upload_dir: Path | None = None) -> dict:
    """Returns non-sensitive storage backend status (never exposes URLs or service keys)."""
    backend = get_storage_backend()
    if backend == "supabase":
        bucket = (os.getenv("SUPABASE_STORAGE_BUCKET", DEFAULT_BUCKET_NAME) or DEFAULT_BUCKET_NAME).strip()
        return {
            "storage_backend": "supabase_private",
            "storage_persistent": True,
            "storage_private_bucket": True,
            "storage_bucket": bucket,
            "storage_uploads_path": f"supabase://{bucket} (private authenticated)",
            "storage_total_files": None,
            "storage_used_bytes": None,
            "storage_used_mb": None,
        }

    base_dir = (upload_dir or Path(os.getenv("UPLOAD_DIR", "uploads"))).resolve()
    upload_bytes = 0
    file_count = 0
    if base_dir.exists():
        for p in base_dir.glob("*"):
            if p.is_file():
                upload_bytes += p.stat().st_size
                file_count += 1
    return {
        "storage_backend": "local_filesystem",
        "storage_persistent": False,
        "storage_private_bucket": False,
        "storage_bucket": None,
        "storage_uploads_path": str(base_dir),
        "storage_total_files": file_count,
        "storage_used_bytes": upload_bytes,
        "storage_used_mb": round(upload_bytes / (1024 * 1024), 2),
    }
