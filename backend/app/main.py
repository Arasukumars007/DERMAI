import asyncio
import hashlib
import logging
import sys
import threading
import time
from io import BytesIO
from weakref import WeakKeyDictionary

import os

import uuid

import datetime

from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Request, Query

from fastapi.middleware.cors import CORSMiddleware

from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from fastapi.staticfiles import StaticFiles

from sqlalchemy.orm import Session

from sqlalchemy.exc import IntegrityError

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")



import tempfile

from .database import Base, engine, get_db, get_database_backend_info
from .memory_utils import (
    MAX_WORKING_IMAGE_DIM,
    read_exif_oriented_size,
    release_memory,
)

from .storage import (
    validate_storage_configuration,
    save_file_from_path,
    delete_files as delete_stored_files,
    read_bytes as read_stored_bytes,
    stream_image_response,
    sanitize_filename as sanitize_stored_filename,
    get_storage_info,
    get_storage_backend,
)

from .models import User, Case, AuditLog, Prediction, Notification

from .schemas import AdminUserCreate, NotificationOut
from .schemas import (

    UserCreate,

    UserOut,

    Token,

    CaseCreate,
    CaseUpdate,

    CaseOut,

    PasswordReset,

    UserProfileUpdate,

    ClinicalReviewUpdate,
    CaseAssignmentUpdate,

    UserRoleUpdate,

    UserStatusUpdate,

    AuditLogOut,

    AnonymizedCaseOut,

    PreprocessingStats,

    AdminStats,

)

from .security import hash_password, verify_password, create_access_token, decode_access_token

from .init_db import run_migrations_and_seed



# Ensure schema migrations, seeds, and persistent storage config are valid
run_migrations_and_seed()
validate_storage_configuration()



UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads")).resolve()

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

oauth2_scheme = HTTPBearer()

app = FastAPI(

    title="DermAI API",

    description="Multi-Role Dermatology Research Platform API supporting Patient, Clinician, Researcher, ML Engineer, and Admin workspaces.",

    version="1.0.0",

)



app_logger = logging.getLogger("dermai.api")
if not app_logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

# Bounded concurrency for memory-intensive endpoints (prevents overlapping spikes >512 MB)
_SEMAPHORE_MAP_LOCK = threading.Lock()
_LOOP_HEAVY_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()
_PREDICT_LOCKS_GUARD = threading.Lock()
_PREDICT_KEY_LOCKS: dict[str, threading.Lock] = {}
MODEL_VERSION_ID = "1.0.0-efficientnet_b0_best"


def _get_heavy_semaphore() -> asyncio.Semaphore:
    """Return a per-event-loop semaphore limiting simultaneous heavy image/AI pipelines to 1."""
    loop = asyncio.get_running_loop()
    with _SEMAPHORE_MAP_LOCK:
        sem = _LOOP_HEAVY_SEMAPHORES.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(1)
            _LOOP_HEAVY_SEMAPHORES[loop] = sem
        return sem


def _get_predict_key_lock(lock_key: str) -> threading.Lock:
    """Return a per-prediction-key lock to serialize concurrent duplicate retries safely."""
    with _PREDICT_LOCKS_GUARD:
        if len(_PREDICT_KEY_LOCKS) > 512:
            for k in list(_PREDICT_KEY_LOCKS.keys())[:256]:
                if not _PREDICT_KEY_LOCKS[k].locked():
                    _PREDICT_KEY_LOCKS.pop(k, None)
        lock = _PREDICT_KEY_LOCKS.get(lock_key)
        if lock is None:
            lock = threading.Lock()
            _PREDICT_KEY_LOCKS[lock_key] = lock
        return lock

# CORS middleware configuration

app.add_middleware(

    CORSMiddleware,

    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080,http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000,http://127.0.0.1:8000"
        ).split(",")
        if origin.strip()
    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],

)


@app.middleware("http")
async def log_requests_and_errors(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if response.status_code >= 500:
            app_logger.error("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, duration_ms)
        return response
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        app_logger.exception("Unhandled error on %s %s (%.2f ms): %s", request.method, request.url.path, duration_ms, exc)
        raise



# Static file serving for uploads (enables direct image inspection & thumbnail preview in UI)

# Uploaded images are served through an authenticated endpoint.





# ---- Startup Hook -----------------------------------------

@app.on_event("startup")

def on_startup():

    run_migrations_and_seed()





# ---- Helper: Audit Logging --------------------------------

def record_audit(

    db: Session,

    action: str,

    details: str = "",

    user: User | None = None,

    request: Request | None = None,

):

    try:

        ip = None

        if request and request.client:

            ip = request.client.host

        log = AuditLog(

            user_id=user.id if user else None,

            user_email=user.email if user else None,

            role=user.clean_role if user else None,

            action=action,

            details=details,

            ip_address=ip,

        )

        db.add(log)

        db.commit()

    except Exception:

        db.rollback()





# ---- Dependency: Current Authenticated User ---------------

def current_user(

    credentials: HTTPAuthorizationCredentials = Depends(oauth2_scheme),

    db: Session = Depends(get_db)

) -> User:



    token = credentials.credentials



    subject = decode_access_token(token)



    if not subject:

        raise HTTPException(status_code=401, detail="Invalid or expired token")



    try:

        user_id = int(subject)

    except (ValueError, TypeError):

        raise HTTPException(status_code=401, detail="Invalid token subject")



    user = db.query(User).filter(User.id == user_id).first()



    if not user:

        raise HTTPException(status_code=401, detail="User not found")



    if not user.is_active:

        raise HTTPException(

            status_code=403,

            detail="Account has been deactivated."

        )



    return user



# ---- Dependency: Role-Based Authorization -----------------

def require_role(allowed_roles: list[str]):

    def role_checker(user: User = Depends(current_user)) -> User:

        clean_role = user.clean_role

        if clean_role not in allowed_roles:

            raise HTTPException(

                status_code=403,

                detail=f"Access forbidden: this endpoint requires one of {allowed_roles} roles. Your role is '{clean_role}'.",

            )

        return user

    return role_checker





# Role shortcut dependencies

require_admin = require_role(["admin"])

require_clinician_or_admin = require_role(["clinician", "admin"])

require_researcher_or_admin = require_role(["researcher", "admin"])

require_ml_or_admin = require_role(["ml_engineer", "admin"])





# ---- Helper: Image Preprocessing Pipeline ----------------
MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 8192
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}


def process_and_save_image(raw_bytes: bytes, filename: str = "upload.jpg", target_dir: Path | None = None):
    """
    Standardized DermAI display preprocessing:
    1. Validate size (<= 10 MB), decode & verify actual image content (JPEG/PNG/WEBP),
       check resolution bounds (64x64 to 8192x8192) and decompression-bomb safety
    2. EXIF orientation transpose & RGB conversion
    3. Save raw/original image safely
    4. Resize maintaining aspect ratio & pad to 224x224 RGB canvas
    5. Save preprocessed image as PNG for deterministic UI/display inspection
    """
    if not raw_bytes or len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image must be non-empty and at most 10 MB")

    out_dir = Path(target_dir).resolve() if target_dir is not None else UPLOAD_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_id = uuid.uuid4().hex
    orig_ext = Path(filename).suffix.lower() if filename else ".jpg"
    if orig_ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        orig_ext = ".jpg"

    original_name = f"{unique_id}_original{orig_ext}"
    processed_name = f"{unique_id}_preprocessed.png"
    original_path = out_dir / original_name
    processed_path = out_dir / processed_name

    try:
        # 1. Verify actual image integrity before reading EXIF metadata or decoding pixels
        with Image.open(BytesIO(raw_bytes)) as verify_im:
            detected_format = (verify_im.format or "").upper()
            if detected_format not in ALLOWED_PIL_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported image content format '{detected_format}'. Upload a valid JPEG, PNG, or WEBP image.",
                )
            verify_im.verify()

        with Image.open(BytesIO(raw_bytes)) as meta_im:
            w, h, orientation = read_exif_oriented_size(meta_im)

        if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
            raise HTTPException(
                status_code=400,
                detail=f"Image resolution {w}x{h} is below minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} pixels.",
            )
        if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
            raise HTTPException(
                status_code=400,
                detail=f"Image resolution {w}x{h} exceeds maximum {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} pixels.",
            )

        ext_by_format = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".png"}
        orig_ext = ext_by_format.get(detected_format, orig_ext)
        original_name = f"{unique_id}_original{orig_ext}"
        original_path = out_dir / original_name

        # 2. Preserve original uploaded bytes directly when JPEG/PNG and no EXIF rotation is needed
        #    (avoids costly full-res PNG optimize=True re-encoding & extra 12MP RGB buffers).
        #    For WEBP (or rotated uploads), persist lossless PNG (<=10MB, JPEG fallback) so
        #    private Supabase Storage (image/jpeg, image/png) accepts the stored artifact cleanly.
        if orientation == 1 and detected_format in {"JPEG", "PNG"}:
            original_path.write_bytes(raw_bytes)
        else:
            with Image.open(BytesIO(raw_bytes)) as rot_im:
                transposed = ImageOps.exif_transpose(rot_im) if orientation != 1 else rot_im
                if detected_format == "JPEG" and transposed.mode != "RGB":
                    save_im = transposed.convert("RGB")
                elif transposed.mode not in ("RGB", "RGBA"):
                    save_im = transposed.convert("RGB")
                else:
                    save_im = transposed
                target_save_fmt = "JPEG" if detected_format == "JPEG" else "PNG"
                if target_save_fmt == "PNG":
                    save_im.save(original_path, format="PNG", compress_level=2)
                else:
                    save_im.save(original_path, format="JPEG", quality=92)
                if original_path.stat().st_size > 10 * 1024 * 1024:
                    rgb_fallback = save_im if save_im.mode == "RGB" else save_im.convert("RGB")
                    original_name = f"{unique_id}_original.jpg"
                    original_path.unlink(missing_ok=True)
                    original_path = out_dir / original_name
                    for q in (92, 86, 78, 70):
                        rgb_fallback.save(original_path, format="JPEG", quality=q)
                        if original_path.stat().st_size <= 10 * 1024 * 1024:
                            break
                    if rgb_fallback is not save_im:
                        rgb_fallback.close()
                    if original_path.stat().st_size > 10 * 1024 * 1024:
                        raise HTTPException(
                            status_code=413,
                            detail="Processed image exceeds the 10 MB storage object limit. Please upload a more compressed image.",
                        )
                if save_im is not transposed:
                    save_im.close()
                if transposed is not rot_im:
                    transposed.close()

        # 3. Generate 224x224 preprocessed thumbnail using bounded draft + in-place resize (no .copy())
        with Image.open(BytesIO(raw_bytes)) as im:
            if detected_format == "JPEG" and max(w, h) > 512:
                try:
                    im.draft("RGB", (512, 512))
                except Exception:
                    pass
            transposed = ImageOps.exif_transpose(im) if orientation != 1 else im
            rgb_im = transposed if transposed.mode == "RGB" else transposed.convert("RGB")
            if rgb_im is transposed:
                rgb_im.load()
            rgb_im.thumbnail((224, 224), Image.Resampling.LANCZOS)

            canvas = Image.new("RGB", (224, 224), "white")
            paste_x = (224 - rgb_im.width) // 2
            paste_y = (224 - rgb_im.height) // 2
            canvas.paste(rgb_im, (paste_x, paste_y))
            canvas.save(processed_path, format="PNG", compress_level=3)
            canvas.close()
            if rgb_im is not transposed:
                rgb_im.close()
            if transposed is not im:
                transposed.close()

    except HTTPException:
        for fp in (original_path, processed_path):
            if fp.exists():
                fp.unlink(missing_ok=True)
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as e:
        for fp in (original_path, processed_path):
            if fp.exists():
                fp.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"The uploaded file is not a valid image: {e}")
    finally:
        release_memory()

    return original_name, processed_name


def _current_inference_telemetry() -> dict:
    """Return inference telemetry without eagerly importing PyTorch at API boot."""
    ai_mod = sys.modules.get("backend.app.ai_model") or sys.modules.get("app.ai_model")
    if ai_mod is not None:
        return ai_mod.get_inference_telemetry()

    default_ckpt = Path(__file__).resolve().parents[2] / "training" / "outputs" / "efficientnet_b0_best.pth"
    ckpt_path = Path(os.getenv("MODEL_CHECKPOINT_PATH", str(default_ckpt)))
    return {
        "model_loaded": False,
        "model_name": "EfficientNet-B0",
        "model_version": "1.0.0-efficientnet_b0_best",
        "checkpoint_exists": ckpt_path.is_file(),
        "total_inferences": 0,
        "avg_inference_ms": None,
        "last_inference_ms": None,
    }


def process_case_image(raw_bytes: bytes, filename: str = "upload.jpg") -> dict:
    """
    Executes full pipeline for case image upload:
    1. Standard display preprocessing (process_and_save_image)
    2. Algorithmic Image Quality Assessment (assess_image_quality)
    3. Experimental Lesion Localization (detect_lesion)
    4. Persists all generated artifacts into private cloud storage when configured
    """
    from .iqa import assess_image_quality
    from .lesion_detector import detect_lesion

    backend = get_storage_backend()
    if backend == "local":
        original_name, processed_name = process_and_save_image(raw_bytes, filename, target_dir=UPLOAD_DIR)
        raw_bytes = b""
        orig_path = UPLOAD_DIR / original_name
        iqa_result = assess_image_quality(orig_path)
        release_memory()
        loc_result = detect_lesion(
            orig_path,
            output_dir=UPLOAD_DIR,
            base_filename=Path(original_name).stem,
        )
        release_memory()
        return {
            "original_name": original_name,
            "processed_name": processed_name,
            "iqa": iqa_result,
            "localization": loc_result,
        }

    # Persistent cloud storage mode (Supabase Private Bucket): process inside temp dir & upload atomically
    uploaded_keys: list[str] = []
    with tempfile.TemporaryDirectory(prefix="dermai_proc_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)
        original_name, processed_name = process_and_save_image(raw_bytes, filename, target_dir=work_dir)
        raw_bytes = b""
        orig_path = work_dir / original_name
        proc_path = work_dir / processed_name

        iqa_result = assess_image_quality(orig_path)
        release_memory()
        loc_result = detect_lesion(
            orig_path,
            output_dir=work_dir,
            base_filename=Path(original_name).stem,
        )
        release_memory()

        artifacts_to_upload: list[tuple[Path, str]] = [
            (orig_path, original_name),
            (proc_path, processed_name),
        ]
        for key in ("mask_filename", "overlay_filename", "roi_filename"):
            fname = loc_result.get(key)
            if fname:
                artifacts_to_upload.append((work_dir / fname, fname))

        try:
            for artifact_path, artifact_name in artifacts_to_upload:
                save_file_from_path(artifact_path, artifact_name)
                uploaded_keys.append(artifact_name)
        except Exception:
            if uploaded_keys:
                delete_stored_files(uploaded_keys, UPLOAD_DIR)
            raise
        finally:
            release_memory()

    return {
        "original_name": original_name,
        "processed_name": processed_name,
        "iqa": iqa_result,
        "localization": loc_result,
    }


# ---- Health -----------------------------------------------

def create_notification(
    db: Session,
    user_id: int,
    event_type: str,
    title: str,
    message: str,
    case_id: int | None = None,
):
    try:
        notif = Notification(
            user_id=user_id,
            case_id=case_id,
            event_type=event_type,
            title=title[:160],
            message=message,
            is_read=False,
        )
        db.add(notif)
        db.commit()
    except Exception:
        db.rollback()


@app.get("/health")
def health():
    telemetry = _current_inference_telemetry()
    if telemetry["model_loaded"]:
        model_readiness = "loaded"
    elif telemetry["checkpoint_exists"]:
        model_readiness = "ready_on_disk"
    elif os.getenv("MODEL_CHECKPOINT_URL", "").strip():
        model_readiness = "remote_configured"
    else:
        model_readiness = "checkpoint_missing"
    db_info = get_database_backend_info()
    storage_info = get_storage_info(UPLOAD_DIR)
    return {
        "status": "ok",
        "api_ready": True,
        "service": "DermAI API",
        "version": "1.0.0",
        "database_backend": db_info["backend"],
        "storage_backend": storage_info["storage_backend"],
        "model_ready": telemetry["model_loaded"] or telemetry["checkpoint_exists"],
        "model_readiness": model_readiness,
        "model_loaded": telemetry["model_loaded"],
        "model_version": telemetry["model_version"],
        "checkpoint_exists": telemetry["checkpoint_exists"],
        "total_inferences": telemetry["total_inferences"],
        "avg_inference_ms": telemetry["avg_inference_ms"],
        "last_inference_ms": telemetry["last_inference_ms"],
    }





# ---- Auth: Register --------------------------------------



# ---- Auth: Register --------------------------------------

@app.post("/auth/register", response_model=UserOut, status_code=200)

def register(payload: UserCreate, request: Request, db: Session = Depends(get_db)):

    if len(payload.password) < 8:

        raise HTTPException(

            status_code=400,

            detail="Password must be at least 8 characters"

        )



    # Only patient accounts can register publicly.

    requested_role = payload.role.strip().lower() if payload.role else "patient"



    if requested_role not in {"patient", "user"}:

        raise HTTPException(

            status_code=403,

            detail="Public registration is restricted to patient accounts. Contact an administrator for other roles."

        )



    role_to_assign = "patient"



    user = User(

        email=payload.email.lower().strip(),

        full_name=payload.full_name.strip(),

        hashed_password=hash_password(payload.password),

        role=role_to_assign,

        is_active=True,

    )



    db.add(user)



    try:

        db.commit()

        db.refresh(user)



        record_audit(

            db,

            "USER_REGISTER",

            f"New user registered with role {user.clean_role}: {user.email}",

            user=user,

            request=request,

        )



    except IntegrityError:

        db.rollback()

        raise HTTPException(

            status_code=409,

            detail="Email is already registered"

        )



    return user

# ---- Auth: Login & Token Handlers -------------------------

async def _handle_login(request: Request, db: Session):

    content_type = request.headers.get("content-type", "")

    identifier = ""

    password = ""

    if "application/json" in content_type:

        body = await request.json()

        identifier = body.get("email") or body.get("username") or ""

        password = body.get("password", "")

    else:

        form = await request.form()

        identifier = form.get("email") or form.get("username") or ""

        password = form.get("password", "")



    if not identifier or not password:

        raise HTTPException(status_code=400, detail="Email/username and password are required")



    user = db.query(User).filter(User.email == identifier.strip().lower()).first()

    if not user or not verify_password(password, user.hashed_password):

        raise HTTPException(status_code=401, detail="Incorrect email or password")



    if not user.is_active:

        raise HTTPException(

            status_code=403,

            detail="This account has been deactivated. Please contact an administrator.",

        )



    clean_role = user.clean_role

    token_str = create_access_token(str(user.id), role=clean_role)

    record_audit(

        db,

        "LOGIN_SUCCESS",

        f"User signed in successfully with authorized role: {clean_role}",

        user=user,

        request=request,

    )

    return Token(access_token=token_str, role=clean_role)




from pydantic import BaseModel

class LoginRequest(BaseModel):
    email: str
    password: str


@app.post("/auth/login", response_model=Token)
async def login(
    payload: LoginRequest,
    request: Request,
    db: Session = Depends(get_db)
):
    return await _handle_login(request, db)     




@app.post("/auth/token", response_model=Token)

async def token(request: Request, db: Session = Depends(get_db)):

    return await _handle_login(request, db)





# ---- Auth: Me --------------------------------------------

@app.get("/auth/me", response_model=UserOut)

def me(user: User = Depends(current_user)):

    return user





@app.patch("/auth/profile", response_model=UserOut)

def update_profile(

    payload: UserProfileUpdate,

    db: Session = Depends(get_db),

    user: User = Depends(current_user),

):

    if payload.full_name is not None:

        trimmed = payload.full_name.strip()

        if trimmed:

            user.full_name = trimmed

    db.commit()

    db.refresh(user)

    return user





# ---- Auth: Google OAuth -----------------------------------

@app.post("/auth/google", response_model=Token)

def google_auth(payload: dict, request: Request, db: Session = Depends(get_db)):

    GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")

    credential = payload.get("credential")

    if not credential:

        raise HTTPException(status_code=400, detail="Missing Google credential token")



    if credential.startswith(("mock:", "dev-google:")):
        raise HTTPException(status_code=403, detail="Mock Google credentials are disabled.")
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=501, detail="Google OAuth is not configured.")
    try:
        from google.oauth2 import id_token
        from google.auth.transport import requests as google_requests
        idinfo = id_token.verify_oauth2_token(
            credential, google_requests.Request(), GOOGLE_CLIENT_ID
        )
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid Google token")
    if not idinfo.get("email_verified"):
        raise HTTPException(status_code=401, detail="Google email is not verified")
    email = idinfo.get("email", "").lower().strip()
    full_name = idinfo.get("name") or email.split("@")[0]

    if not email:

        raise HTTPException(status_code=400, detail="Google account has no email address")



    # Find or create user

    user = db.query(User).filter(User.email == email).first()

    if not user:

        user = User(

            email=email,

            full_name=full_name,

            hashed_password=hash_password(uuid.uuid4().hex + uuid.uuid4().hex),

            role="patient",

            is_active=True,

        )

        db.add(user)

        try:

            db.commit()

            db.refresh(user)

            record_audit(db, "GOOGLE_REGISTER", f"Google user created: {email}", user=user, request=request)

        except IntegrityError:

            db.rollback()

            user = db.query(User).filter(User.email == email).first()



    if not user.is_active:

        raise HTTPException(status_code=403, detail="Account has been deactivated.")



    clean_role = user.clean_role

    record_audit(db, "GOOGLE_LOGIN", f"Google login successful for {email}", user=user, request=request)

    return Token(access_token=create_access_token(str(user.id), role=clean_role), role=clean_role)





# ---- Auth: Password Reset / Recovery ---------------------

@app.post("/auth/reset-password", status_code=200)
def reset_password():
    raise HTTPException(
        status_code=403,
        detail="Password reset is temporarily disabled until verified recovery is implemented.",
    )


# ---- Auth: Quick Login (For seamless demo/test access) ----

@app.post("/auth/quick-login", response_model=Token)
def quick_login():
    raise HTTPException(status_code=403, detail="Quick login is disabled for security.")


# ---- Cases: Create (supports JSON and Multipart with Image) ---

@app.post("/cases", response_model=CaseOut, status_code=200)

@app.post("/cases/", response_model=CaseOut, status_code=200)

async def create_case(

    request: Request,

    db: Session = Depends(get_db),

    user: User = Depends(current_user),

):

    content_type = request.headers.get("content-type", "")

    title = ""

    notes = ""

    image_file = None



    if "application/json" in content_type:

        body = await request.json()

        title = body.get("title", "")

        notes = body.get("notes") or body.get("patient_notes") or ""

    else:

        form = await request.form()

        title = form.get("title", "")

        notes = form.get("notes") or form.get("patient_notes") or ""

        form_file = form.get("image")

        if form_file and hasattr(form_file, "read"):

            image_file = form_file



    if not title or not str(title).strip():

        raise HTTPException(status_code=400, detail="Case title is required")



    case = Case(

        title=str(title).strip(),

        notes=str(notes).strip() if notes else "",

        owner_id=user.id,

        clinical_status="pending_review",

    )



    uploaded_names: list[str] = []
    if image_file:

        raw = await image_file.read()

        img_info = process_case_image(raw, getattr(image_file, "filename", "upload.jpg"))

        case.image_filename = img_info["original_name"]

        case.processed_filename = img_info["processed_name"]

        case.image_quality_status = img_info["iqa"]["overall_quality"]

        case.image_quality_details = img_info["iqa"]

        case.localization_status = img_info["localization"]["localization_status"]

        case.localization_method = img_info["localization"].get("localization_method")

        case.localization_failure_reason = img_info["localization"].get("failure_reason")

        case.lesion_bbox = img_info["localization"]["bbox"]

        case.mask_filename = img_info["localization"]["mask_filename"]

        case.overlay_filename = img_info["localization"]["overlay_filename"]

        case.roi_filename = img_info["localization"]["roi_filename"]

        uploaded_names = [
            name for name in (
                case.image_filename,
                case.processed_filename,
                case.mask_filename,
                case.overlay_filename,
                case.roi_filename,
            ) if name
        ]

    try:
        db.add(case)
        db.commit()
        db.refresh(case)
    except Exception:
        db.rollback()
        if uploaded_names:
            delete_stored_files(uploaded_names, UPLOAD_DIR)
        raise

    if case.image_quality_status == "poor":
        create_notification(
            db,
            user_id=user.id,
            case_id=case.id,
            event_type="poor_image_quality",
            title=f"Low Image Quality Detected (Case #{case.id})",
            message="The uploaded photo for this case was flagged as poor visual quality (blur, exposure, or contrast). Consider retaking a clearer photo.",
        )

    record_audit(

        db,

        "CASE_CREATED",

        f"Case ID {case.id} created by {user.email}",

        user=user,

        request=request,

    )

    return case





# ---- Cases: List (Patient scope vs Clinician/Admin) -------

@app.get("/cases", response_model=list[CaseOut])

@app.get("/cases/", response_model=list[CaseOut])

def list_cases(db: Session = Depends(get_db), user: User = Depends(current_user)):

    # Standard patient dashboard lists only their own personal cases

    return db.query(Case).filter(Case.owner_id == user.id).order_by(Case.created_at.desc()).all()





# ---- Cases: Get Single Case (With strict ownership check) -

@app.get("/cases/{case_id}", response_model=CaseOut)

def get_case(case_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):

    case = db.query(Case).filter(Case.id == case_id).first()

    if not case:

        raise HTTPException(status_code=404, detail="Case not found")



    # Strict privacy requirement: Patients can only view own cases; clinicians only assigned cases
    if user.clean_role == "clinician":
        if case.assigned_clinician_id != user.id:
            raise HTTPException(
                status_code=403,
                detail="Forbidden: You are not assigned to this case.",
            )
    elif user.clean_role != "admin" and case.owner_id != user.id:

        raise HTTPException(

            status_code=403,

            detail="Forbidden: You do not have permission to access another patient's case record.",

        )



    # Researchers must use the anonymized endpoint /researcher/cases

    if user.clean_role == "researcher" and case.owner_id != user.id:

        raise HTTPException(

            status_code=403,

            detail="Forbidden: Researchers must access de-identified cases through the /researcher workspace to preserve patient privacy.",

        )



    return case



@app.patch("/cases/{case_id}", response_model=CaseOut)
def update_case(
    case_id: int,
    payload: CaseUpdate,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    is_assigned_clinician = (
        user.clean_role == "clinician" and case.assigned_clinician_id == user.id
    )
    if case.owner_id != user.id and user.clean_role != "admin" and not is_assigned_clinician:
        raise HTTPException(
            status_code=403,
            detail="Forbidden: You can only update your own cases.",
        )

    if payload.title is not None:
        clean_title = payload.title.strip()
        if not clean_title:
            raise HTTPException(status_code=400, detail="Case title cannot be empty.")
        if len(clean_title) > 160:
            raise HTTPException(status_code=400, detail="Case title must be at most 160 characters.")
        case.title = clean_title

    new_notes = payload.notes if payload.notes is not None else payload.patient_notes
    if new_notes is not None:
        case.notes = new_notes.strip()

    db.commit()
    db.refresh(case)
    record_audit(
        db,
        "CASE_UPDATED",
        f"Case ID {case_id} updated",
        user=user,
        request=request,
    )
    return case


# ---- Cases: Retrieve Saved AI Prediction ------------------

@app.get("/cases/{case_id}/prediction")

def get_case_prediction(

    case_id: int,

    db: Session = Depends(get_db),

    user: User = Depends(current_user),

):

    # Verify that the case exists

    case = db.query(Case).filter(Case.id == case_id).first()



    if not case:

        raise HTTPException(status_code=404, detail="Case not found.")



    # Case owner, administrator, or assigned clinician can access its prediction
    is_assigned_clinician = (
        user.clean_role == "clinician" and case.assigned_clinician_id == user.id
    )
    if case.owner_id != user.id and user.clean_role != "admin" and not is_assigned_clinician:

        raise HTTPException(

            status_code=403,

            detail="You do not have permission to access this prediction.",

        )



    # Retrieve the most recent saved prediction for this case

    prediction = (

        db.query(Prediction)

        .filter(Prediction.case_id == case_id)

        .order_by(Prediction.created_at.desc(), Prediction.id.desc())

        .first()

    )



    if not prediction:

        return {"prediction": None}



    return {

        "prediction": {

            "prediction_id": prediction.id,

            "case_id": prediction.case_id,

            "model_name": prediction.model_name,

            "model_version": prediction.model_version or MODEL_VERSION_ID,

            "image_version": prediction.image_version,

            "predicted_class": prediction.predicted_class,

            "confidence": prediction.confidence,

            "class_probabilities": prediction.class_probabilities,

            "created_at": prediction.created_at.isoformat(),

        }

    }





# ---- Cases: Delete Case (Owner or Admin only) -------------

@app.delete("/cases/{case_id}")

def delete_case(case_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(current_user)):

    case = db.query(Case).filter(Case.id == case_id).first()

    if not case:

        raise HTTPException(status_code=404, detail="Case not found")



    # Only case owner or administrator can delete

    if case.owner_id != user.id and user.clean_role != "admin":

        raise HTTPException(status_code=403, detail="Forbidden: You cannot delete another user's case record.")



    files_to_remove = [
        case.image_filename,
        case.processed_filename,
        case.mask_filename,
        case.overlay_filename,
        case.roi_filename,
    ]

    db.query(Prediction).filter(Prediction.case_id == case.id).delete()
    db.query(Notification).filter(Notification.case_id == case.id).delete()
    db.delete(case)

    db.commit()

    delete_stored_files(files_to_remove, UPLOAD_DIR)

    record_audit(

        db,

        "CASE_DELETED",

        f"Case {case_id} deleted by {user.email} (role: {user.clean_role})",

        user=user,

        request=request,

    )

    return {"status": "deleted", "id": case_id}





# ---- Cases: Upload Image ----------------------------------

@app.post("/cases/{case_id}/image", response_model=CaseOut)

async def upload_image(

    case_id: int,

    image: UploadFile = File(...),

    request: Request = None,

    db: Session = Depends(get_db),

    user: User = Depends(current_user),

):

    case = db.query(Case).filter(Case.id == case_id).first()

    if not case:

        raise HTTPException(status_code=404, detail="Case not found")



    if case.owner_id != user.id and user.clean_role != "admin":

        raise HTTPException(status_code=403, detail="Forbidden: You cannot upload images to another user's case.")



    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:

        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WEBP image")



    async with _get_heavy_semaphore():
        raw = await image.read()
        if not raw or len(raw) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Image must be non-empty and at most 10 MB")
        app_logger.info("POST /cases/%s/image start: bytes=%d content_type=%s", case_id, len(raw), image.content_type)

        img_info = process_case_image(raw, image.filename or "upload.jpg")
        del raw
        release_memory()
    app_logger.info(
        "POST /cases/%s/image processed: quality=%s loc=%s",
        case_id,
        img_info["iqa"]["overall_quality"],
        img_info["localization"]["localization_status"],
    )



    old_filenames = [
        case.image_filename,
        case.processed_filename,
        case.mask_filename,
        case.overlay_filename,
        case.roi_filename,
    ]

    case.image_filename = img_info["original_name"]

    case.processed_filename = img_info["processed_name"]

    case.image_quality_status = img_info["iqa"]["overall_quality"]

    case.image_quality_details = img_info["iqa"]

    case.localization_status = img_info["localization"]["localization_status"]

    case.localization_method = img_info["localization"].get("localization_method")

    case.localization_failure_reason = img_info["localization"].get("failure_reason")

    case.lesion_bbox = img_info["localization"]["bbox"]

    case.mask_filename = img_info["localization"]["mask_filename"]

    case.overlay_filename = img_info["localization"]["overlay_filename"]

    case.roi_filename = img_info["localization"]["roi_filename"]

    new_filenames = [
        name for name in (
            case.image_filename,
            case.processed_filename,
            case.mask_filename,
            case.overlay_filename,
            case.roi_filename,
        ) if name
    ]

    try:
        db.commit()
        db.refresh(case)
    except Exception:
        db.rollback()
        delete_stored_files(new_filenames, UPLOAD_DIR)
        raise

    # Remove replaced artifacts after commit succeeds
    delete_stored_files(old_filenames, UPLOAD_DIR)

    if case.image_quality_status == "poor":
        create_notification(
            db,
            user_id=case.owner_id,
            case_id=case.id,
            event_type="poor_image_quality",
            title=f"Low Image Quality Detected (Case #{case.id})",
            message="Uploaded image quality was assessed as poor. A clearer photo may improve research analysis.",
        )

    record_audit(

        db,

        "IMAGE_UPLOADED",

        f"Image uploaded & preprocessed to 224x224 RGB for case ID {case_id}",

        user=user,

        request=request,

    )

    return case





# ==========================================================

# 4. CLINICIAN / DERMATOLOGIST WORKSPACE ENDPOINTS

# ==========================================================

@app.get("/clinician/cases", response_model=list[CaseOut])

def clinician_list_cases(

    query: str | None = None,

    clinical_status: str | None = None,

    db: Session = Depends(get_db),

    clinician: User = Depends(require_clinician_or_admin),

):

    q = db.query(Case)
    if clinician.clean_role == "clinician":
        q = q.filter(Case.assigned_clinician_id == clinician.id)

    if clinical_status and clinical_status != "all":

        q = q.filter(Case.clinical_status == clinical_status)

    if query:

        pattern = f"%{query}%"

        q = q.filter((Case.title.ilike(pattern)) | (Case.notes.ilike(pattern)))

    return q.order_by(Case.created_at.desc()).all()





@app.get("/clinician/cases/{case_id}", response_model=CaseOut)

def clinician_get_case(

    case_id: int,

    db: Session = Depends(get_db),

    clinician: User = Depends(require_clinician_or_admin),

):

    case = db.query(Case).filter(Case.id == case_id).first()

    if not case:

        raise HTTPException(status_code=404, detail="Case not found")

    if clinician.clean_role == "clinician" and case.assigned_clinician_id != clinician.id:
        raise HTTPException(
            status_code=403,
            detail="Forbidden: You are not assigned to this case.",
        )

    return case





@app.patch("/clinician/cases/{case_id}/review", response_model=CaseOut)

def clinician_review_case(

    case_id: int,

    payload: ClinicalReviewUpdate,

    request: Request,

    db: Session = Depends(get_db),

    clinician: User = Depends(require_clinician_or_admin),

):

    case = db.query(Case).filter(Case.id == case_id).first()

    if not case:

        raise HTTPException(status_code=404, detail="Case not found")

    if clinician.clean_role == "clinician" and case.assigned_clinician_id != clinician.id:
        raise HTTPException(
            status_code=403,
            detail="Forbidden: You are not assigned to this case.",
        )

    valid_statuses = {

        "pending_review",

        "reviewed",

        "requires_followup",

        "benign_appearance",

        "suspicious_biopsy_needed",

        "inconclusive",

    }

    if payload.clinical_status not in valid_statuses:

        raise HTTPException(

            status_code=400,

            detail=f"Invalid clinical status. Must be one of: {sorted(list(valid_statuses))}",

        )



    case.clinical_status = payload.clinical_status

    case.clinician_notes = payload.clinician_notes

    case.reviewed_by_id = clinician.id

    case.reviewed_at = datetime.datetime.utcnow()

    db.commit()

    db.refresh(case)



    record_audit(

        db,

        "CLINICAL_REVIEW_SUBMITTED",

        f"Clinician {clinician.email} updated Case {case_id} status to '{case.clinical_status}'",

        user=clinician,

        request=request,

    )

    create_notification(
        db,
        user_id=case.owner_id,
        case_id=case.id,
        event_type="clinician_review_completed",
        title=f"Clinician Review Completed (Case #{case.id})",
        message=f"Review status updated to '{case.clinical_status}' by {clinician.full_name}.",
    )

    return case





# ==========================================================

# 5. MEDICAL RESEARCHER WORKSPACE ENDPOINTS (ANONYMIZED)

# ==========================================================

@app.get("/researcher/datasets")

def researcher_get_datasets(

    db: Session = Depends(get_db),

    researcher: User = Depends(require_researcher_or_admin),

):

    total_preprocessed = db.query(Case).filter(Case.processed_filename.isnot(None)).count()

    return [

        {

            "id": "dermai-standardized-224",

            "name": "DermAI Standardized 224×224 RGB Lesion Cohort",

            "version": "1.0",

            "sample_count": total_preprocessed,

            "license": "Restricted Academic & Clinical Research (IRB Ref #DA-2026-R01)",

            "compliance": "De-identification not independently verified",

            "color_space": "RGB 3-channel",

            "input_resolution": "224 × 224 pixels",

            "status": "active_approved",

        },

        {
            "id": "pad-ufes-20",
            "name": "PAD-UFES-20 Skin Lesion Dataset",
            "version": "PAD-UFES-20",
            "sample_count": 2298,
            "license": "Original PAD-UFES-20 usage terms require verification",
            "compliance": "Local files verified; access approval not independently verified",
            "color_space": "RGB clinical images",
            "input_resolution": "Original images; resized to 224 x 224 for inference",
            "status": "local_dataset_verified",
        },

    ]






# PAD-UFES-20 local dataset explorer
# Only expose image identifiers, split, and diagnostic labels.
# Do not expose the source CSV's patient metadata.

from csv import DictReader
from fastapi.responses import FileResponse

PADUFES_IMAGE_DIR = Path(
    os.getenv(
        "PADUFES_IMAGE_DIR",
        str(
            Path.home() / "OneDrive" / "Documents" / "Downloads"
            / "PAD-UFES-20" / "images" / "extracted"
        ),
    )
)

PADUFES_SPLIT_DIR = Path(
    os.getenv(
        "PADUFES_SPLIT_DIR",
        str(
            Path.home() / "Downloads" / "DermAI_Milestone1"
            / "DermAI_Milestone1" / "outputs" / "splits"
        ),
    )
)

PADUFES_CLASSES = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}


def padufes_load_index():
    if not PADUFES_IMAGE_DIR.is_dir():
        raise HTTPException(503, "PAD-UFES-20 image directory unavailable")

    files = {
        path.name.lower(): path
        for path in PADUFES_IMAGE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    records = []
    image_index = {}

    for split in ("train", "val", "test"):
        csv_path = PADUFES_SPLIT_DIR / f"{split}.csv"

        if not csv_path.is_file():
            raise HTTPException(503, f"PAD-UFES-20 {split} split unavailable")

        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = DictReader(stream)

            if not {"img_id", "diagnostic"}.issubset(reader.fieldnames or []):
                raise HTTPException(503, "Invalid PAD-UFES-20 split columns")

            for row in reader:
                filename = Path(row["img_id"]).name
                label = row["diagnostic"].strip().upper()
                path = files.get(filename.lower())

                if path is None or label not in PADUFES_CLASSES:
                    raise HTTPException(
                        503, "PAD-UFES-20 dataset index is inconsistent"
                    )

                if filename in image_index:
                    raise HTTPException(
                        503, "Duplicate PAD-UFES-20 image identifier"
                    )

                image_index[filename] = path
                records.append({
                    "image_id": filename,
                    "diagnostic": label,
                    "split": split,
                })

    return records, image_index


@app.get("/researcher/padufes/images")
def researcher_padufes_images(
    split: str = Query("all"),
    diagnostic: str = Query("all"),
    page: int = Query(1, ge=1),
    page_size: int = Query(24, ge=1, le=100),
    researcher: User = Depends(require_researcher_or_admin),
):
    if split not in {"all", "train", "val", "test"}:
        raise HTTPException(422, "Invalid dataset split")

    diagnostic = diagnostic.upper()

    if diagnostic not in PADUFES_CLASSES | {"ALL"}:
        raise HTTPException(422, "Invalid diagnostic class")

    records, _ = padufes_load_index()

    filtered = [
        record for record in records
        if (split == "all" or record["split"] == split)
        and (
            diagnostic == "ALL"
            or record["diagnostic"] == diagnostic
        )
    ]

    start = (page - 1) * page_size

    return {
        "dataset": "PAD-UFES-20",
        "total": len(filtered),
        "page": page,
        "page_size": page_size,
        "items": filtered[start:start + page_size],
    }


@app.get("/researcher/padufes/image/{image_id}")
def researcher_padufes_image(
    image_id: str,
    researcher: User = Depends(require_researcher_or_admin),
):
    _, image_index = padufes_load_index()

    path = image_index.get(image_id)

    if path is None:
        raise HTTPException(404, "Dataset image not found")

    return FileResponse(path)


@app.get("/researcher/cases", response_model=list[AnonymizedCaseOut])

def researcher_list_anonymized_cases(

    quality_status: str | None = None,

    clinical_status: str | None = None,

    db: Session = Depends(get_db),

    researcher: User = Depends(require_researcher_or_admin),

):

    # Returns de-identified records only. Strictly no patient names, emails, or personal IDs.

    q = db.query(Case)

    if quality_status and quality_status != "all":

        q = q.filter(Case.image_quality_status == quality_status)

    if clinical_status and clinical_status != "all":

        q = q.filter(Case.clinical_status == clinical_status)



    cases = q.order_by(Case.created_at.desc()).all()

    results = []

    for c in cases:

        results.append(

            AnonymizedCaseOut(

                case_uid=f"ANON-CASE-{c.id:05d}",

                created_date=c.created_at.strftime("%Y-%m-%d"),

                image_quality_status=c.image_quality_status or "not_assessed",

                clinical_status=c.clinical_status or "pending_review",

                has_image=bool(c.image_filename),


                preprocessed_image_url=f"/uploads/{c.processed_filename}" if c.processed_filename else None,

                image_dimensions="224x224 RGB",

                anonymized_notes=None,

            )

        )

    return results





@app.post("/researcher/export")

def researcher_export_data(

    request: Request,

    db: Session = Depends(get_db),

    researcher: User = Depends(require_researcher_or_admin),

):

    cases = db.query(Case).all()

    export_payload = {

        "dataset_name": "DermAI_Anonymized_Export_v1.0",

        "exported_at": datetime.datetime.utcnow().isoformat() + "Z",

        "exported_by_role": researcher.clean_role,

        "compliance_declaration": "Research export; privacy compliance has not been independently verified.",

        "record_count": len(cases),

        "records": [

            {

                "case_uid": f"ANON-CASE-{c.id:05d}",

                "created_date": c.created_at.strftime("%Y-%m-%d"),

                "image_quality_status": c.image_quality_status,

                "clinical_status": c.clinical_status,

                "preprocessed_tensor_file": c.processed_filename,

            }

            for c in cases

        ],

    }



    record_audit(

        db,

        "RESEARCH_DATA_EXPORT",

        f"De-identified dataset exported ({len(cases)} records) by {researcher.email}",

        user=researcher,

        request=request,

    )

    return export_payload





# ==========================================================

# 6. DATA SCIENTIST / ML ENGINEER WORKSPACE ENDPOINTS

# ==========================================================

@app.get("/ml/pipeline/status", response_model=PreprocessingStats)

def ml_pipeline_status(

    db: Session = Depends(get_db),

    ml_eng: User = Depends(require_ml_or_admin),

):

    total = db.query(Case).filter(Case.image_filename.isnot(None)).count()

    preprocessed = db.query(Case).filter(Case.processed_filename.isnot(None)).count()

    return PreprocessingStats(

        total_images=total,

        preprocessed_images=preprocessed,

        target_dimension="224x224",

        color_space="RGB (3-channel)",

        resampling_filter="Lanczos",

        normalization_target="[0.0, 1.0] Tensor Normalized",

        active_pipeline_version="v1.0-standardized",

    )






@app.get("/ml/experiments")
def ml_experiments_list(
    db: Session = Depends(get_db),
    ml_eng: User = Depends(require_ml_or_admin),
):
    import json

    comparison_path = (
        Path(__file__).resolve().parents[2]
        / "training"
        / "outputs"
        / "model_comparison"
        / "model_comparison_summary.json"
    )

    if not comparison_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model comparison results are unavailable."
        )

    with comparison_path.open(encoding="utf-8") as stream:
        comparison = json.load(stream)

    results = []
    recommended_key = (comparison.get("recommended_baseline") or {}).get("key", "baseline")

    # Ordered list of (json_key, display_name, backbone_tag, is_new_arch)
    experiment_registry = [
        ("baseline",     "EfficientNet-B0 Baseline",          "EfficientNet-B0",      False),
        ("mobilenet_v3", "MobileNet-V3-Large (5-Epoch)",      "MobileNet-V3-Large",   True),
        ("swin_t",       "Swin-T Vision Transformer (Frozen)", "Swin-T (Transformer)", True),
        ("ensemble",     "Validation-Weighted Soft Ensemble", "EffNet-B0 + MV3 + Swin-T", True),
        ("resnet50",     "ResNet-50",                         "ResNet-50",            True),
    ]

    for key, display_name, backbone_tag, is_new_arch in experiment_registry:
        result = comparison.get(key)

        if not isinstance(result, dict):
            continue

        results.append({
            "experiment_id": key,
            "model_architecture": display_name,
            "backbone": backbone_tag,
            "new_architecture": is_new_arch,
            "recommended_baseline": key == recommended_key,
            "status": result.get("status", "Evaluated"),
            "status_note": result.get("reason"),
            "target_resolution": "224x224x3",
            "purpose": "PAD-UFES-20 skin lesion classification",
            "training_dataset": "PAD-UFES-20",
            "ethics_approval": "Not independently verified",
            "training_epochs": result.get("training_epochs"),
            "best_epoch": result.get("best_epoch"),
            "val_accuracy": result.get("val_accuracy"),
            "val_macro_f1": result.get("val_macro_f1"),
            "test_images": result.get("test_images"),
            "accuracy": result.get("accuracy"),
            "balanced_accuracy": result.get("balanced_accuracy"),
            "macro_precision": result.get("macro_precision"),
            "macro_recall": result.get("macro_recall"),
            "macro_f1": result.get("macro_f1"),
            "weighted_f1": result.get("weighted_f1"),
            "mcc": result.get("mcc"),
            "roc_auc_ovr_macro": result.get("roc_auc_ovr_macro"),
            "roc_auc_ovr_weighted": result.get("roc_auc_ovr_weighted"),
            "latency_ms_per_image": result.get("latency_ms_per_image"),
            "num_parameters": result.get("num_parameters"),
            "checkpoint_size_mb": result.get("checkpoint_size_mb"),
        })

    return results


@app.get("/ml/artifacts/{artifact_name}")
def ml_evaluation_artifact(
    artifact_name: str,
    ml_eng: User = Depends(require_ml_or_admin),
):
    outputs_root = Path(__file__).resolve().parents[2] / "training" / "outputs"
    allowed_artifacts = {
        "comparison_chart": outputs_root / "model_comparison" / "architecture_comparison_chart.png",
        "eff_confusion_matrix": outputs_root / "model_comparison" / "efficientnet_b0_confusion_matrix.png",
        "mv3_confusion_matrix": outputs_root / "model_comparison" / "mobilenet_v3_confusion_matrix.png",
        "eff_roc_curves": outputs_root / "model_comparison" / "efficientnet_b0_roc_curves.png",
        "mv3_roc_curves": outputs_root / "model_comparison" / "mobilenet_v3_roc_curves.png",
        "mv3_training_curves": outputs_root / "mobilenet_v3_5epoch" / "mobilenet_v3_5epoch_curves.png",
        "exp1_training_curves": outputs_root / "experiment1" / "experiment1_training_curves.png",
        "swin_t_confusion_matrix": outputs_root / "model_comparison" / "swin_t_confusion_matrix.png",
        "swin_t_roc_curves": outputs_root / "model_comparison" / "swin_t_roc_curves.png",
        "swin_t_training_curves": outputs_root / "swin_t" / "swin_t_curves.png",
        "ensemble_confusion_matrix": outputs_root / "model_comparison" / "ensemble_confusion_matrix.png",
        "ensemble_roc_curves": outputs_root / "model_comparison" / "ensemble_roc_curves.png",
    }
    target = allowed_artifacts.get(artifact_name)
    if target is None or not target.is_file():
        raise HTTPException(status_code=404, detail="ML evaluation artifact not found.")
    return FileResponse(path=str(target), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/ml/metrics")
def ml_model_metrics(
    db: Session = Depends(get_db),
    ml_eng: User = Depends(require_ml_or_admin),
):
    import json

    summary_path = (
        Path(__file__).resolve().parents[2]
        / "training"
        / "outputs"
        / "evaluation_summary.json"
    )

    if not summary_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model evaluation summary is unavailable."
        )

    with summary_path.open(encoding="utf-8") as f:
        summary = json.load(f)

    return {
        "status": "model_evaluated",
        "pipeline_phase": "training_and_evaluation_completed",
        "active_deep_learning_model": summary.get("model"),
        "test_images": summary.get("test_images"),
        "accuracy": summary.get("accuracy"),
        "macro_f1": summary.get("macro_f1"),
        "weighted_f1": summary.get("weighted_f1"),
        "classes": summary.get("classes", []),
        "medical_safety_notice": (
            "Research-use model evaluated on a held-out PAD-UFES-20 "
            "test split. Results do not establish clinical safety, "
            "generalizability, or diagnostic approval."
        ),
        "preprocessing_readiness": (
            "224x224 RGB preprocessing implemented; "
            "end-to-end validation remains required."
        ),
    }



@app.get("/admin/analytics")
def admin_advanced_analytics(
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    from collections import Counter
    from datetime import datetime, timedelta

    users = db.query(User).all()
    cases = db.query(Case).all()
    predictions = db.query(Prediction).all()

    today = datetime.utcnow().date()
    start = today - timedelta(days=29)

    registration_counts = Counter(
        u.created_at.date()
        for u in users
        if u.created_at and start <= u.created_at.date() <= today
    )

    case_counts = Counter(
        c.created_at.date()
        for c in cases
        if c.created_at and start <= c.created_at.date() <= today
    )

    daily_trends = [
        {
            "date": (start + timedelta(days=i)).isoformat(),
            "registrations": registration_counts[
                start + timedelta(days=i)
            ],
            "cases": case_counts[
                start + timedelta(days=i)
            ],
        }
        for i in range(30)
    ]

    role_counts = Counter(u.clean_role for u in users)

    clinical_counts = Counter(
        c.clinical_status or "unknown"
        for c in cases
    )

    prediction_counts = Counter(
        p.predicted_class or "unknown"
        for p in predictions
    )

    preprocessed = sum(
        1 for c in cases if c.processed_filename
    )

    return {
        "total_users": len(users),
        "active_users": sum(1 for u in users if u.is_active),
        "total_cases": len(cases),
        "total_predictions": len(predictions),
        "preprocessed_cases": preprocessed,
        "pending_preprocessing": len(cases) - preprocessed,
        "daily_trends": daily_trends,
        "role_distribution": dict(role_counts),
        "clinical_status_distribution": dict(clinical_counts),
        "prediction_distribution": dict(prediction_counts),
        "generated_at": datetime.utcnow().isoformat(),
    }


@app.get("/admin/stats", response_model=AdminStats)

def admin_get_stats(

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    users = db.query(User).all()

    cases = db.query(Case).all()

    preprocessed_count = sum(1 for c in cases if c.processed_filename)

    active_users_count = sum(1 for u in users if u.is_active)

    logs_count = db.query(AuditLog).count()



    role_counts = {"patient": 0, "clinician": 0, "researcher": 0, "ml_engineer": 0, "admin": 0}

    for u in users:

        r = u.clean_role

        role_counts[r] = role_counts.get(r, 0) + 1



    return AdminStats(

        total_users=len(users),

        role_breakdown=role_counts,

        total_cases=len(cases),

        preprocessed_images=preprocessed_count,

        active_users=active_users_count,

        total_audit_logs=logs_count,

        uptime_status="healthy",

    )






@app.post("/admin/users", response_model=UserOut, status_code=201)
def admin_create_user(
    payload: AdminUserCreate,
    request: Request,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    from .schemas import VALID_ROLES

    email = payload.email.strip().lower()
    full_name = payload.full_name.strip()
    role = payload.role.strip().lower()

    if not full_name:
        raise HTTPException(
            status_code=400,
            detail="Full name is required"
        )

    if len(payload.password) < 8:
        raise HTTPException(
            status_code=400,
            detail="Password must contain at least 8 characters"
        )

    if role not in VALID_ROLES:
        raise HTTPException(
            status_code=400,
            detail="Invalid user role"
        )

    if db.query(User).filter(User.email == email).first():
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists"
        )

    user = User(
        email=email,
        full_name=full_name,
        hashed_password=hash_password(payload.password),
        role=role,
        is_active=True,
    )

    db.add(user)

    try:
        db.commit()
        db.refresh(user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists"
        )

    record_audit(
        db,
        "ADMIN_USER_CREATE",
        f"Administrator created user ID {user.id} with role {user.clean_role}",
        request=request,
        user=admin,
    )

    return user


@app.get("/admin/users", response_model=list[UserOut])

def admin_list_users(

    q: str | None = None,

    role: str | None = None,

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    query = db.query(User)

    if role and role != "all":

        query = query.filter(User.role == role)

    if q:

        pat = f"%{q}%"

        query = query.filter((User.email.ilike(pat)) | (User.full_name.ilike(pat)))

    return query.order_by(User.id.asc()).all()





@app.patch("/admin/users/{user_id}/role", response_model=UserOut)

def admin_update_user_role(

    user_id: int,

    payload: UserRoleUpdate,

    request: Request,

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    target_user = db.query(User).filter(User.id == user_id).first()

    if not target_user:

        raise HTTPException(status_code=404, detail="User not found")



    old_role = target_user.clean_role

    target_user.role = payload.role

    db.commit()

    db.refresh(target_user)



    record_audit(

        db,

        "ADMIN_ROLE_CHANGE",

        f"Admin {admin.email} modified user {target_user.email} role from '{old_role}' to '{payload.role}'",

        user=admin,

        request=request,

    )

    return target_user





@app.patch("/admin/users/{user_id}/status", response_model=UserOut)

def admin_update_user_status(

    user_id: int,

    payload: UserStatusUpdate,

    request: Request,

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    target_user = db.query(User).filter(User.id == user_id).first()

    if not target_user:

        raise HTTPException(status_code=404, detail="User not found")



    # Prevent admin from deactivating their own account

    if target_user.id == admin.id and not payload.is_active:

        raise HTTPException(

            status_code=400,

            detail="Security constraint: You cannot deactivate your own administrator account.",

        )



    target_user.is_active = payload.is_active

    db.commit()

    db.refresh(target_user)



    action_label = "ACTIVATED" if payload.is_active else "DEACTIVATED"

    record_audit(

        db,

        f"ADMIN_USER_{action_label}",

        f"Admin {admin.email} set account status of {target_user.email} to {payload.is_active}",

        user=admin,

        request=request,

    )

    return target_user





@app.get("/admin/audit-logs", response_model=list[AuditLogOut])

def admin_get_audit_logs(

    limit: int = Query(50, ge=1, le=200),

    action: str | None = None,

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    q = db.query(AuditLog)

    if action and action != "all":

        q = q.filter(AuditLog.action.ilike(f"%{action}%"))

    return q.order_by(AuditLog.timestamp.desc()).limit(limit).all()





@app.get("/admin/system-health")

def admin_system_health(

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    from sqlalchemy import text

    db_connected = False
    try:
        db.execute(text("SELECT 1"))
        db_connected = True
    except Exception:
        db_connected = False

    db_info = get_database_backend_info()
    storage_info = get_storage_info(UPLOAD_DIR)
    telemetry = _current_inference_telemetry()

    db_label = (
        "Supabase PostgreSQL (TLS)"
        if db_info["backend"] == "postgresql"
        else "SQLite (WAL enabled)"
    )

    return {
        "status": "healthy" if db_connected else "degraded",
        "api_version": "1.0.0",
        "environment": os.getenv("APP_ENV", "development"),
        "database": db_label,
        "database_connected": db_connected,
        "database_persistent": db_info["persistent"],
        "database_tls_enforced": db_info["tls_enforced"],
        "database_session_pooler": db_info["session_pooler"],
        **storage_info,
        "supported_roles": ["patient", "clinician", "researcher", "ml_engineer", "admin"],
        "medical_safety_guardrails": "Enforced: No unvalidated clinical predictions",
        "ai_telemetry": telemetry,
    }





@app.get("/admin/cases", response_model=list[CaseOut])

def admin_list_cases(

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    """Platform-wide case access strictly restricted to authorized administrators."""

    return db.query(Case).order_by(Case.created_at.desc()).all()


@app.patch("/admin/cases/{case_id}/assign", response_model=CaseOut)
def admin_assign_case(
    case_id: int,
    payload: CaseAssignmentUpdate,
    request: Request,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    prev_clinician_id = case.assigned_clinician_id

    if payload.clinician_id is None:
        case.assigned_clinician_id = None
        db.commit()
        db.refresh(case)
        record_audit(
            db,
            "CASE_UNASSIGNED",
            f"Admin unassigned case ID {case_id} (previous clinician ID: {prev_clinician_id})",
            user=admin,
            request=request,
        )
        return case

    target_clinician = db.query(User).filter(User.id == payload.clinician_id).first()
    if not target_clinician:
        raise HTTPException(status_code=404, detail="Target clinician user not found")

    if target_clinician.clean_role != "clinician":
        raise HTTPException(
            status_code=400,
            detail=f"User {target_clinician.email} does not have the clinician role.",
        )

    if not target_clinician.is_active:
        raise HTTPException(
            status_code=400,
            detail=f"Clinician {target_clinician.email} is inactive and cannot be assigned cases.",
        )

    case.assigned_clinician_id = target_clinician.id
    db.commit()
    db.refresh(case)
    record_audit(
        db,
        "CASE_ASSIGNED",
        f"Admin assigned case ID {case_id} to clinician {target_clinician.email} (ID: {target_clinician.id}, previous: {prev_clinician_id})",
        user=admin,
        request=request,
    )
    return case





@app.get("/admin/storage")

def admin_get_storage(

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    """Storage footprint information strictly restricted to authorized administrators."""

    return admin_system_health(db=db, admin=admin)



# ==========================================================

# DERM AI - EFFICIENTNET-B0 PREDICTION API

# ==========================================================



def _prediction_response_from_row(record: Prediction, case: Case, deduplicated: bool = False) -> dict:
    probs = dict(record.class_probabilities or {})
    top_predictions = [
        {"class": cls_name, "probability": prob}
        for cls_name, prob in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
    ]
    payload = {
        "model": record.model_name,
        "model_version": record.model_version or MODEL_VERSION_ID,
        "image_version": record.image_version,
        "predicted_class": record.predicted_class,
        "confidence": record.confidence,
        "class_probabilities": probs,
        "top_predictions": top_predictions,
        "device": "cpu",
        "research_notice": (
            "Experimental research prediction only. "
            "Not intended for clinical diagnosis."
        ),
        "prediction_id": record.id,
        "case_id": case.id,
        "created_at": record.created_at.isoformat(),
        "deduplicated": deduplicated,
    }
    if case.image_quality_status == "poor":
        payload["quality_warning"] = (
            "Notice: The uploaded image was assessed as having poor visual quality (e.g., blur, poor exposure, or low contrast). "
            "Predictions should be interpreted with extreme caution. A clearer photo is recommended."
        )
        if case.image_quality_details:
            payload["quality_details"] = case.image_quality_details
    return payload


@app.post("/predict")

async def predict_image(

    image: UploadFile = File(...),

    case_id: int = Form(...),

    idempotency_key: str | None = Form(None),

    force_reanalyze: bool = Form(False),

    request: Request = None,

    user: User = Depends(current_user),

    db: Session = Depends(get_db),

):

    allowed_types = {

        "image/jpeg",

        "image/png",

        "image/webp",

    }



    if image.content_type not in allowed_types:

        raise HTTPException(

            status_code=415,

            detail="Upload a JPG, PNG, or WEBP image.",

        )



    # Verify that this case belongs to the logged-in user before heavy reads/inference
    case = db.query(Case).filter(

        Case.id == case_id,

        Case.owner_id == user.id,

    ).first()



    if not case:

        raise HTTPException(

            status_code=404,

            detail="Case not found or access denied.",

        )

    header_idem = request.headers.get("X-Idempotency-Key") if request else None
    raw_idem = (idempotency_key or header_idem or "").strip()
    clean_idem = raw_idem[:128] if raw_idem else None

    async with _get_heavy_semaphore():
        raw_bytes = await image.read()

        if not raw_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty.",
            )

        if len(raw_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="Image size must not exceed 10 MB.",
            )

        image_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        upload_label = Path(image.filename or "upload").name[:64]
        image_version = f"{case.image_filename or 'direct'}:{upload_label}:{image_sha256[:16]}"
        model_ver = MODEL_VERSION_ID
        lock_key = (
            f"idem:{case.id}:{image_version}:{model_ver}:{clean_idem}"
            if clean_idem
            else f"ver:{case.id}:{image_version}:{model_ver}"
        )

        with _get_predict_key_lock(lock_key):
            try:
                if not force_reanalyze:
                    existing_pred = None
                    if clean_idem:
                        existing_pred = (
                            db.query(Prediction)
                            .filter(
                                Prediction.case_id == case.id,
                                Prediction.idempotency_key == clean_idem,
                                Prediction.image_version == image_version,
                                Prediction.model_version == model_ver,
                            )
                            .order_by(Prediction.id.desc())
                            .first()
                        )
                    if existing_pred is None:
                        existing_pred = (
                            db.query(Prediction)
                            .filter(
                                Prediction.case_id == case.id,
                                Prediction.image_version == image_version,
                                Prediction.model_version == model_ver,
                            )
                            .order_by(Prediction.id.desc())
                            .first()
                        )
                    if existing_pred is not None:
                        app_logger.info(
                            "POST /predict idempotent cache hit: case_id=%s prediction_id=%s",
                            case.id,
                            existing_pred.id,
                        )
                        return _prediction_response_from_row(existing_pred, case, deduplicated=True)

                from .ai_model import MODEL_VERSION, predict_skin_image

                app_logger.info(
                    "POST /predict start: case_id=%s bytes=%d content_type=%s",
                    case_id,
                    len(raw_bytes),
                    image.content_type,
                )
                result = predict_skin_image(raw_bytes)
                del raw_bytes
                release_memory()

                active_model_ver = result.get("model_version") or MODEL_VERSION
                prediction_record = Prediction(
                    case_id=case.id,
                    user_id=user.id,
                    model_name=result["model"],
                    model_version=active_model_ver,
                    image_version=image_version,
                    idempotency_key=None if force_reanalyze else clean_idem,
                    predicted_class=result["predicted_class"],
                    confidence=result["confidence"],
                    class_probabilities=result["class_probabilities"],
                )

                try:
                    db.add(prediction_record)
                    db.commit()
                    db.refresh(prediction_record)
                except IntegrityError:
                    db.rollback()
                    if clean_idem and not force_reanalyze:
                        raced = (
                            db.query(Prediction)
                            .filter(
                                Prediction.case_id == case.id,
                                Prediction.idempotency_key == clean_idem,
                                Prediction.image_version == image_version,
                                Prediction.model_version == active_model_ver,
                            )
                            .first()
                        )
                        if raced is not None:
                            return _prediction_response_from_row(raced, case, deduplicated=True)
                    raise

                app_logger.info(
                    "POST /predict persisted: case_id=%s prediction_id=%s class=%s",
                    case.id,
                    prediction_record.id,
                    result["predicted_class"],
                )

                result["prediction_id"] = prediction_record.id
                result["case_id"] = case.id
                result["image_version"] = image_version
                result["created_at"] = prediction_record.created_at.isoformat()
                result["deduplicated"] = False

                create_notification(
                    db,
                    user_id=user.id,
                    case_id=case.id,
                    event_type="analysis_completed",
                    title=f"AI Analysis Completed (Case #{case.id})",
                    message=f"Research classification completed ({result['predicted_class']}, model {result.get('model_version', result['model'])}).",
                )

                # Quality advisory if image quality was assessed as poor
                if case.image_quality_status == "poor":
                    result["quality_warning"] = (
                        "Notice: The uploaded image was assessed as having poor visual quality (e.g., blur, poor exposure, or low contrast). "
                        "Predictions should be interpreted with extreme caution. A clearer photo is recommended."
                    )
                    if case.image_quality_details:
                        result["quality_details"] = case.image_quality_details

                return result

            except ValueError as exc:
                db.rollback()
                raise HTTPException(
                    status_code=400,
                    detail=str(exc),
                )

            except FileNotFoundError:
                db.rollback()
                raise HTTPException(
                    status_code=503,
                    detail="AI model checkpoint is unavailable.",
                )

            except Exception as exc:
                db.rollback()
                raise HTTPException(
                    status_code=500,
                    detail=f"Prediction failed: {str(exc)}",
                )







@app.post("/ai/gradcam")

async def gradcam_prediction(

    file: UploadFile = File(...),

    user: User = Depends(current_user),

):

    allowed_types = {"image/jpeg", "image/png", "image/webp"}



    if file.content_type not in allowed_types:

        raise HTTPException(

            status_code=415,

            detail="Only JPEG, PNG, and WEBP images are supported.",

        )

    async with _get_heavy_semaphore():
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty.",
            )

        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds 10 MB.",
            )

        try:
            with Image.open(BytesIO(image_bytes)) as verify_im:
                detected_fmt = str(verify_im.format or "").upper()
                if detected_fmt not in ALLOWED_PIL_FORMATS:
                    raise HTTPException(
                        status_code=415,
                        detail=f"Unsupported image content format '{detected_fmt}'. Only JPEG, PNG, and WEBP images are supported.",
                    )
                verify_im.verify()

            from .gradcam import generate_gradcam

            app_logger.info("POST /ai/gradcam start: bytes=%d content_type=%s", len(image_bytes), file.content_type)
            result = generate_gradcam(image_bytes)
            app_logger.info("POST /ai/gradcam complete: class=%s", result.get("predicted_class"))
            return result

        except HTTPException:
            raise
        except (ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid or corrupted image file: {exc}",
            )
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="AI model checkpoint is unavailable.",
            )
        finally:
            image_bytes = b""
            release_memory()


# ---- Protected Uploaded Images ----
@app.get("/uploads/{filename}")
def protected_uploaded_image(
    filename: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    from sqlalchemy import or_

    clean_filename = sanitize_stored_filename(filename)

    query = db.query(Case).filter(
        or_(
            Case.image_filename == clean_filename,
            Case.processed_filename == clean_filename,
            Case.mask_filename == clean_filename,
            Case.overlay_filename == clean_filename,
            Case.roi_filename == clean_filename,
        )
    )

    role = user.clean_role

    if role == "patient":
        query = query.filter(Case.owner_id == user.id)

    elif role == "admin":
        pass

    elif role == "clinician":
        query = query.filter(Case.assigned_clinician_id == user.id)

    elif role == "researcher":
        if os.getenv("APP_ENV", "development").strip().lower() == "production":
            raise HTTPException(status_code=403, detail="Research image access requires approval")
        # Explicitly forbid researchers from accessing original/raw patient photographs
        is_raw = db.query(Case).filter(Case.image_filename == clean_filename).first()
        if is_raw:
            raise HTTPException(status_code=403, detail="Forbidden: Researchers cannot access original raw patient images.")
        query = query.filter(Case.image_filename != clean_filename)

    else:
        raise HTTPException(status_code=403, detail="Access denied")

    if query.first() is None:
        raise HTTPException(status_code=404, detail="Image not found")

    return stream_image_response(clean_filename, upload_dir=UPLOAD_DIR)


# ---- Case Image Quality & Lesion Localization Details ----
@app.get("/cases/{case_id}/quality")
def get_case_image_quality(
    case_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    is_assigned = (user.clean_role == "clinician" and case.assigned_clinician_id == user.id)
    if case.owner_id != user.id and user.clean_role != "admin" and not is_assigned:
        raise HTTPException(status_code=403, detail="Forbidden: Access denied to case quality details.")

    if not case.image_quality_details:
        if case.image_filename:
            raw_img_bytes = read_stored_bytes(case.image_filename, UPLOAD_DIR)
            if raw_img_bytes:
                from .iqa import assess_image_quality

                details = assess_image_quality(raw_img_bytes)
                case.image_quality_status = details["overall_quality"]
                case.image_quality_details = details
                db.commit()
                return details
        return {
            "overall_quality": case.image_quality_status or "not_assessed",
            "message": "Detailed image quality metrics not yet computed for this historical case.",
        }

    return case.image_quality_details


@app.get("/cases/{case_id}/localization")
def get_case_lesion_localization(
    case_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    is_assigned = (user.clean_role == "clinician" and case.assigned_clinician_id == user.id)
    if case.owner_id != user.id and user.clean_role != "admin" and not is_assigned:
        raise HTTPException(status_code=403, detail="Forbidden: Access denied to case localization details.")

    return {
        "localization_status": case.localization_status or "not_attempted",
        "localization_method": case.localization_method,
        "failure_reason": case.localization_failure_reason,
        "bbox": case.lesion_bbox,
        "mask_filename": case.mask_filename,
        "overlay_filename": case.overlay_filename,
        "roi_filename": case.roi_filename,
        "disclaimer": "Experimental heuristic lesion localization for research visualization only. Not clinically certified.",
    }


# ---- Case Prediction History (Multi-Run Comparison) -------
@app.get("/cases/{case_id}/predictions")
def list_case_predictions(
    case_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found.")

    is_assigned_clinician = (user.clean_role == "clinician" and case.assigned_clinician_id == user.id)
    if case.owner_id != user.id and user.clean_role != "admin" and not is_assigned_clinician:
        raise HTTPException(status_code=403, detail="Forbidden: You do not have permission to view these predictions.")

    rows = (
        db.query(Prediction)
        .filter(Prediction.case_id == case_id)
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .all()
    )
    return {
        "case_id": case_id,
        "count": len(rows),
        "predictions": [
            {
                "prediction_id": p.id,
                "case_id": p.case_id,
                "model_name": p.model_name,
                "model_version": p.model_version or MODEL_VERSION_ID,
                "image_version": p.image_version,
                "predicted_class": p.predicted_class,
                "confidence": p.confidence,
                "class_probabilities": p.class_probabilities,
                "created_at": p.created_at.isoformat(),
            }
            for p in rows
        ],
    }


# ---- Protected Case Report Export (JSON & CSV) ------------
@app.get("/cases/{case_id}/report")
def export_case_report(
    case_id: int,
    format: str = Query("json"),
    request: Request = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    import csv
    import io
    import json
    from fastapi.responses import Response

    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found.")

    is_assigned_clinician = (user.clean_role == "clinician" and case.assigned_clinician_id == user.id)
    if case.owner_id != user.id and user.clean_role != "admin" and not is_assigned_clinician:
        raise HTTPException(status_code=403, detail="Forbidden: You do not have permission to export this case report.")

    fmt = (format or "json").strip().lower()
    if fmt not in {"json", "csv"}:
        raise HTTPException(status_code=400, detail="Unsupported format. Use 'json' or 'csv'.")

    latest_pred = (
        db.query(Prediction)
        .filter(Prediction.case_id == case_id)
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .first()
    )

    report_payload = {
        "report_title": "DermAI Case Screening & Research Report",
        "generated_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "case": {
            "id": case.id,
            "title": case.title,
            "notes": case.notes,
            "created_at": case.created_at.isoformat(),
            "clinical_status": case.clinical_status,
            "clinician_notes": case.clinician_notes,
            "reviewed_at": case.reviewed_at.isoformat() if case.reviewed_at else None,
        },
        "image_quality_assessment": {
            "status": case.image_quality_status,
            "details": case.image_quality_details,
        },
        "lesion_localization": {
            "status": case.localization_status,
            "method": case.localization_method,
            "failure_reason": case.localization_failure_reason,
            "bbox": case.lesion_bbox,
            "note": "Experimental heuristic computer-vision region proposal only; not clinically validated.",
        },
        "ai_prediction": (
            {
                "prediction_id": latest_pred.id,
                "model_name": latest_pred.model_name,
                "model_version": latest_pred.model_version or MODEL_VERSION_ID,
                "image_version": latest_pred.image_version,
                "predicted_class": latest_pred.predicted_class,
                "confidence": latest_pred.confidence,
                "class_probabilities": latest_pred.class_probabilities,
                "explainability_method": "Grad-CAM (features[-1], on-demand visual overlay)",
                "created_at": latest_pred.created_at.isoformat(),
            }
            if latest_pred
            else None
        ),
        "research_disclaimer": (
            "DermAI is an experimental research, screening, and clinical decision-support prototype. "
            "Predictions and confidence scores are not medical diagnoses. Always consult a qualified dermatologist."
        ),
    }

    record_audit(
        db,
        "CASE_REPORT_GENERATED",
        f"Case {case_id} report exported ({fmt}) by {user.email}",
        user=user,
        request=request,
    )
    create_notification(
        db,
        user_id=user.id,
        case_id=case.id,
        event_type="report_generated",
        title=f"Case Report Generated (Case #{case.id})",
        message=f"Generated {fmt.upper()} report for '{case.title}'.",
    )

    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Section", "Field", "Value"])
        writer.writerow(["Case", "ID", case.id])
        writer.writerow(["Case", "Title", case.title])
        writer.writerow(["Case", "Created At", case.created_at.isoformat()])
        writer.writerow(["Case", "Clinical Status", case.clinical_status])
        writer.writerow(["Case", "Clinician Notes", case.clinician_notes or ""])
        writer.writerow(["IQA", "Quality Status", case.image_quality_status])
        writer.writerow(["Localization", "Status", case.localization_status or "not_attempted"])
        if latest_pred:
            writer.writerow(["AI Prediction", "Model Name", latest_pred.model_name])
            writer.writerow(["AI Prediction", "Model Version", "1.0.0-efficientnet_b0_best"])
            writer.writerow(["AI Prediction", "Predicted Class", latest_pred.predicted_class])
            writer.writerow(["AI Prediction", "Confidence", f"{latest_pred.confidence:.6f}"])
            writer.writerow(["AI Prediction", "Timestamp", latest_pred.created_at.isoformat()])
            for cls_k, prob_v in sorted((latest_pred.class_probabilities or {}).items()):
                writer.writerow(["Class Probability", cls_k, f"{prob_v:.6f}"])
        writer.writerow(["Disclaimer", "Research Notice", report_payload["research_disclaimer"]])
        return Response(
            content="\ufeff" + buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="dermai_case_{case_id}_report.csv"'},
        )

    return Response(
        content=json.dumps(report_payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="dermai_case_{case_id}_report.json"'},
    )


# ---- Lightweight In-App Notifications ---------------------
@app.get("/notifications", response_model=list[NotificationOut])
def list_my_notifications(
    unread_only: bool = False,
    limit: int = Query(30, ge=1, le=100),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    q = db.query(Notification).filter(Notification.user_id == user.id)
    if unread_only:
        q = q.filter(Notification.is_read.is_(False))
    return q.order_by(Notification.created_at.desc(), Notification.id.desc()).limit(limit).all()


@app.patch("/notifications/{notif_id}/read", response_model=NotificationOut)
def mark_notification_read(
    notif_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    notif = db.query(Notification).filter(Notification.id == notif_id, Notification.user_id == user.id).first()
    if not notif:
        raise HTTPException(status_code=404, detail="Notification not found.")
    notif.is_read = True
    db.commit()
    db.refresh(notif)
    return notif


@app.patch("/notifications/read-all")
def mark_all_notifications_read(
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    updated = (
        db.query(Notification)
        .filter(Notification.user_id == user.id, Notification.is_read.is_(False))
        .update({"is_read": True})
    )
    db.commit()
    return {"marked_read": updated}

