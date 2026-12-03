import os
import logging
from sqlalchemy import text
from .database import engine, SessionLocal, Base
from .models import User, Case, AuditLog, Prediction, Notification
from .security import hash_password

logger = logging.getLogger("dermai.db")


def run_migrations_and_seed():
    """
    Creates missing tables and applies idempotent schema migrations for SQLite
    (local development/testing) and PostgreSQL (Supabase cloud production),
    without overwriting or deleting existing accounts, cases, predictions, or logs.
    """
    is_prod = os.getenv("APP_ENV", "development").strip().lower() == "production"

    # 1. Ensure schema tables exist (fail loudly in production if external DB is unreachable)
    Base.metadata.create_all(bind=engine)

    # 2. Idempotent column migrations
    if engine.dialect.name == "sqlite":
        try:
            with engine.connect() as conn:
                user_cols = [row[1] for row in conn.execute(text("PRAGMA table_info(users)")).fetchall()]
                if "is_active" not in user_cols:
                    conn.execute(text("ALTER TABLE users ADD COLUMN is_active BOOLEAN DEFAULT 1 NOT NULL"))
                    conn.commit()

                case_cols = [row[1] for row in conn.execute(text("PRAGMA table_info(cases)")).fetchall()]
                if "clinical_status" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN clinical_status VARCHAR(50) DEFAULT 'pending_review' NOT NULL"))
                    conn.commit()
                if "clinician_notes" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN clinician_notes TEXT"))
                    conn.commit()
                if "reviewed_by_id" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN reviewed_by_id INTEGER"))
                    conn.commit()
                if "reviewed_at" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN reviewed_at DATETIME"))
                    conn.commit()
                if "assigned_clinician_id" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN assigned_clinician_id INTEGER REFERENCES users(id)"))
                    conn.commit()
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_cases_assigned_clinician_id ON cases (assigned_clinician_id)"))
                conn.commit()

                if "image_quality_details" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN image_quality_details JSON"))
                    conn.commit()
                if "localization_status" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN localization_status VARCHAR(50) DEFAULT 'not_attempted'"))
                    conn.commit()
                if "lesion_bbox" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN lesion_bbox JSON"))
                    conn.commit()
                if "mask_filename" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN mask_filename VARCHAR(255)"))
                    conn.commit()
                if "overlay_filename" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN overlay_filename VARCHAR(255)"))
                    conn.commit()
                if "roi_filename" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN roi_filename VARCHAR(255)"))
                    conn.commit()
                if "localization_method" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN localization_method VARCHAR(160)"))
                    conn.commit()
                if "localization_failure_reason" not in case_cols:
                    conn.execute(text("ALTER TABLE cases ADD COLUMN localization_failure_reason TEXT"))
                    conn.commit()

                pred_cols = [row[1] for row in conn.execute(text("PRAGMA table_info(predictions)")).fetchall()]
                if "model_version" not in pred_cols:
                    conn.execute(text("ALTER TABLE predictions ADD COLUMN model_version VARCHAR(100)"))
                    conn.commit()
                if "image_version" not in pred_cols:
                    conn.execute(text("ALTER TABLE predictions ADD COLUMN image_version VARCHAR(255)"))
                    conn.commit()
                if "idempotency_key" not in pred_cols:
                    conn.execute(text("ALTER TABLE predictions ADD COLUMN idempotency_key VARCHAR(128)"))
                    conn.commit()
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_predictions_idempotency_key ON predictions (idempotency_key)"))
                conn.execute(text("DROP INDEX IF EXISTS ux_predictions_case_idempotency"))
                conn.execute(text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS ux_predictions_case_idempotency "
                    "ON predictions (case_id, image_version, model_version, idempotency_key) WHERE idempotency_key IS NOT NULL"
                ))
                conn.commit()

                conn.execute(text("UPDATE users SET role = 'patient' WHERE role = 'user'"))
                conn.commit()
        except Exception as e:
            logger.warning(f"SQLite migration check warning: {e}")

    elif engine.dialect.name == "postgresql":
        try:
            with engine.connect() as conn:
                # Users table idempotent columns
                conn.execute(text("ALTER TABLE users ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE"))

                # Cases table idempotent columns (matches models.Case exactly with PostgreSQL types)
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS clinical_status VARCHAR(50) NOT NULL DEFAULT 'pending_review'"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS clinician_notes TEXT"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS reviewed_by_id INTEGER REFERENCES users(id)"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMP"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS assigned_clinician_id INTEGER REFERENCES users(id)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_cases_assigned_clinician_id ON cases (assigned_clinician_id)"))

                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS image_quality_details JSON"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS localization_status VARCHAR(50) DEFAULT 'not_attempted'"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS localization_method VARCHAR(160)"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS localization_failure_reason TEXT"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS lesion_bbox JSON"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS mask_filename VARCHAR(255)"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS overlay_filename VARCHAR(255)"))
                conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS roi_filename VARCHAR(255)"))

                # Predictions table idempotent retry/version metadata (preserves existing rows)
                conn.execute(text("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS model_version VARCHAR(100)"))
                conn.execute(text("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS image_version VARCHAR(255)"))
                conn.execute(text("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(128)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_predictions_idempotency_key ON predictions (idempotency_key)"))
                conn.execute(text("DROP INDEX IF EXISTS ux_predictions_case_idempotency"))
                conn.execute(text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS ux_predictions_case_idempotency "
                    "ON predictions (case_id, image_version, model_version, idempotency_key) WHERE idempotency_key IS NOT NULL"
                ))

                conn.execute(text("UPDATE users SET role = 'patient' WHERE role = 'user'"))
                conn.commit()
        except Exception as e:
            if is_prod:
                raise
            logger.warning(f"PostgreSQL migration check warning: {e}")

    # 3. Idempotent production administrator initialization (preserves all existing users & data)
    if is_prod:
        admin_email = os.getenv("ADMIN_EMAIL", "").strip().lower()
        admin_password = os.getenv("ADMIN_PASSWORD", "")

        if not admin_email or "@" not in admin_email or len(admin_password) < 16 or len(admin_password.encode("utf-8")) > 72:
            raise RuntimeError("Secure administrator credentials are required.")

        db = SessionLocal()
        try:
            existing = db.query(User).filter(User.email == admin_email).first()

            if existing is None:
                admin = User(
                    email=admin_email,
                    full_name="DermAI Administrator",
                    hashed_password=hash_password(admin_password),
                    role="admin",
                    is_active=True,
                )
                db.add(admin)
                db.commit()
                logger.info("Production administrator created.")
            elif existing.role != "admin":
                raise RuntimeError("Administrator email already in use.")
        finally:
            db.close()

        return

    # 4. Seed default demo accounts ONLY in non-production local development/test mode
    demo_users = [
        {
            "email": "patient@dermai.local",
            "full_name": "Sarah Jenkins (Patient)",
            "password": "Patient123!",
            "role": "patient",
        },
        {
            "email": "clinician@dermai.local",
            "full_name": "Dr. Elena Rostova, MD (Dermatologist)",
            "password": "Clinician123!",
            "role": "clinician",
        },
        {
            "email": "researcher@dermai.local",
            "full_name": "Prof. Marcus Vance, PhD (Researcher)",
            "password": "Researcher123!",
            "role": "researcher",
        },
        {
            "email": "ml@dermai.local",
            "full_name": "Alex Chen (Lead ML Engineer)",
            "password": "MlEngineer123!",
            "role": "ml_engineer",
        },
        {
            "email": "admin@dermai.local",
            "full_name": "System Administrator",
            "password": "Admin123!",
            "role": "admin",
        },
    ]

    db = SessionLocal()
    try:
        patient_user = None
        for u in demo_users:
            existing = db.query(User).filter(User.email == u["email"]).first()
            if not existing:
                new_user = User(
                    email=u["email"],
                    full_name=u["full_name"],
                    hashed_password=hash_password(u["password"]),
                    role=u["role"],
                    is_active=True,
                )
                db.add(new_user)
                db.commit()
                db.refresh(new_user)
                if u["role"] == "patient":
                    patient_user = new_user
            else:
                if existing.role != u["role"]:
                    existing.role = u["role"]
                    db.commit()
                if u["role"] == "patient":
                    patient_user = existing

        # Ensure sample case exists for local development demo
        if patient_user:
            existing_case = db.query(Case).filter(Case.owner_id == patient_user.id).first()
            if not existing_case:
                sample_case = Case(
                    title="Atypical Pigmented Lesion on Left Shoulder",
                    notes="Patient reports slight border asymmetry observed over 4 months. Fitzpatrick Type II.",
                    image_quality_status="preprocessed",
                    clinical_status="pending_review",
                    owner_id=patient_user.id,
                )
                db.add(sample_case)
                db.commit()
                db.refresh(sample_case)

                log = AuditLog(
                    user_id=patient_user.id,
                    user_email=patient_user.email,
                    role="patient",
                    action="SYSTEM_INIT",
                    details=f"Sample clinical case #{sample_case.id} provisioned for demo.",
                )
                db.add(log)
                db.commit()
    finally:
        db.close()
