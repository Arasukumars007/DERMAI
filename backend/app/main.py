from .ai_model import predict_skin_image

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

from fastapi import File, UploadFile, HTTPException

from .gradcam import generate_gradcam



load_dotenv(Path(__file__).resolve().parent.parent / ".env")



from .database import Base, engine, get_db

from .models import User, Case, AuditLog, Prediction

from .schemas import AdminUserCreate
from .schemas import (

    UserCreate,

    UserOut,

    Token,

    CaseCreate,

    CaseOut,

    PasswordReset,

    UserProfileUpdate,

    ClinicalReviewUpdate,

    UserRoleUpdate,

    UserStatusUpdate,

    AuditLogOut,

    AnonymizedCaseOut,

    PreprocessingStats,

    AdminStats,

)

from .security import hash_password, verify_password, create_access_token, decode_access_token

from .init_db import run_migrations_and_seed



# Ensure schema migrations and seeds are executed

run_migrations_and_seed()



UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads")).resolve()

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

oauth2_scheme = HTTPBearer()

app = FastAPI(

    title="DermAI API",

    description="Multi-Role Dermatology Research Platform API supporting Patient, Clinician, Researcher, ML Engineer, and Admin workspaces.",

    version="1.0.0",

)



# CORS middleware configuration

app.add_middleware(

    CORSMiddleware,

    allow_origins=[

        "http://localhost:5173",

        "http://127.0.0.1:5173",

        "http://localhost:3000",

        "http://127.0.0.1:3000",

        "http://localhost:8000",

        "http://127.0.0.1:8000",

    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],

)



# Static file serving for uploads (enables direct image inspection & thumbnail preview in UI)

app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")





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

def process_and_save_image(raw_bytes: bytes, filename: str = "upload.jpg"):

    """

    Standardized DermAI preprocessing:

    1. EXIF orientation transpose & RGB conversion

    2. Save raw/original image safely

    3. Resize maintaining aspect ratio & pad to 224x224 RGB canvas

    4. Save preprocessed image as PNG for deterministic downstream AI model input

    """

    if not raw_bytes or len(raw_bytes) > 10 * 1024 * 1024:

        raise HTTPException(status_code=400, detail="Image must be non-empty and at most 10 MB")



    unique_id = uuid.uuid4().hex

    orig_ext = Path(filename).suffix.lower() if filename else ".jpg"

    if orig_ext not in {".jpg", ".jpeg", ".png", ".webp"}:

        orig_ext = ".jpg"



    original_name = f"{unique_id}_original{orig_ext}"

    processed_name = f"{unique_id}_preprocessed.png"

    original_path = UPLOAD_DIR / original_name

    processed_path = UPLOAD_DIR / processed_name



    try:

        from io import BytesIO

        with Image.open(BytesIO(raw_bytes)) as im:

            # Step 1: Correct EXIF orientation and ensure 3-channel RGB

            im = ImageOps.exif_transpose(im).convert("RGB")

            im.save(original_path, quality=95)



            # Step 2: Thumbnail resize keeping proportions

            im_copy = im.copy()

            im_copy.thumbnail((224, 224), Image.Resampling.LANCZOS)



            # Step 3: Centered padding on 224x224 white canvas

            canvas = Image.new("RGB", (224, 224), "white")

            paste_x = (224 - im_copy.width) // 2

            paste_y = (224 - im_copy.height) // 2

            canvas.paste(im_copy, (paste_x, paste_y))

            canvas.save(processed_path, format="PNG")

    except (UnidentifiedImageError, OSError) as e:

        raise HTTPException(status_code=400, detail=f"The uploaded file is not a valid image: {e}")



    return original_name, processed_name





# ---- Health -----------------------------------------------

@app.get("/health")

def health():

    return {"status": "ok", "service": "DermAI API", "version": "1.0.0"}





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



    if image_file:

        raw = await image_file.read()

        orig_name, proc_name = process_and_save_image(raw, getattr(image_file, "filename", "upload.jpg"))

        case.image_filename = orig_name

        case.processed_filename = proc_name

        case.image_quality_status = "preprocessed"



    db.add(case)

    db.commit()

    db.refresh(case)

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



    # Strict privacy requirement: Patients can NEVER view another patient's private case

    if user.clean_role not in {"clinician", "admin"} and case.owner_id != user.id:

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



    # Only the case owner or an administrator can access its prediction

    if case.owner_id != user.id and user.clean_role != "admin":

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



    if case.image_filename:

        try:

            (UPLOAD_DIR / case.image_filename).unlink(missing_ok=True)

        except Exception:

            pass

    if case.processed_filename:

        try:

            (UPLOAD_DIR / case.processed_filename).unlink(missing_ok=True)

        except Exception:

            pass



    db.delete(case)

    db.commit()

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



    raw = await image.read()

    orig_name, proc_name = process_and_save_image(raw, image.filename or "upload.jpg")



    case.image_filename = orig_name

    case.processed_filename = proc_name

    case.image_quality_status = "preprocessed"

    db.commit()

    db.refresh(case)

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

                raw_image_url=f"/uploads/{c.image_filename}" if c.image_filename else None,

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

    for key, display_name in [
        ("baseline", "EfficientNet-B0 Baseline"),
        ("experiment1", "Experiment 1"),
    ]:
        result = comparison.get(key)

        if not isinstance(result, dict):
            continue

        results.append({
            "experiment_id": key,
            "model_architecture": display_name,
            "backbone": (
                "EfficientNet-B0"
                if key == "baseline"
                else "See training configuration"
            ),
            "status": "Evaluated",
            "target_resolution": "224x224x3",
            "purpose": "PAD-UFES-20 skin lesion classification",
            "training_dataset": "PAD-UFES-20",
            "ethics_approval": "Not independently verified",
            "test_images": result.get("test_images"),
            "accuracy": result.get("accuracy"),
            "macro_f1": result.get("macro_f1"),
            "weighted_f1": result.get("weighted_f1"),
        })

    return results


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

    # Compute uploads directory size

    upload_bytes = 0

    file_count = 0

    if UPLOAD_DIR.exists():

        for p in UPLOAD_DIR.glob("*"):

            if p.is_file():

                upload_bytes += p.stat().st_size

                file_count += 1



    return {

        "status": "healthy",

        "api_version": "1.0.0",

        "environment": "Development / Research Prototype",

        "database": "SQLite (WAL enabled)",

        "database_connected": True,

        "storage_uploads_path": str(UPLOAD_DIR),

        "storage_total_files": file_count,

        "storage_used_bytes": upload_bytes,

        "storage_used_mb": round(upload_bytes / (1024 * 1024), 2),

        "supported_roles": ["patient", "clinician", "researcher", "ml_engineer", "admin"],

        "medical_safety_guardrails": "Enforced: No unvalidated clinical predictions",

    }





@app.get("/admin/cases", response_model=list[CaseOut])

def admin_list_cases(

    db: Session = Depends(get_db),

    admin: User = Depends(require_admin),

):

    """Platform-wide case access strictly restricted to authorized administrators."""

    return db.query(Case).order_by(Case.created_at.desc()).all()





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



@app.post("/predict")

async def predict_image(

    image: UploadFile = File(...),

    case_id: int = Form(...),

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



    # Verify that this case belongs to the logged-in user

    case = db.query(Case).filter(

        Case.id == case_id,

        Case.owner_id == user.id,

    ).first()



    if not case:

        raise HTTPException(

            status_code=404,

            detail="Case not found or access denied.",

        )



    try:

        result = predict_skin_image(raw_bytes)



        prediction_record = Prediction(

            case_id=case.id,

            user_id=user.id,

            model_name=result["model"],

            predicted_class=result["predicted_class"],

            confidence=result["confidence"],

            class_probabilities=result["class_probabilities"],

        )



        db.add(prediction_record)

        db.commit()

        db.refresh(prediction_record)



        result["prediction_id"] = prediction_record.id

        result["case_id"] = case.id

        result["created_at"] = prediction_record.created_at.isoformat()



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

    allowed_types = {"image/jpeg", "image/png"}



    if file.content_type not in allowed_types:

        raise HTTPException(

            status_code=415,

            detail="Only JPEG and PNG images are supported.",

        )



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

        result = generate_gradcam(image_bytes)

        return result



    except ValueError as exc:

        raise HTTPException(

            status_code=400,

            detail=str(exc),

        )
