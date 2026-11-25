import logging
from datetime import datetime
import sqlite3
from sqlalchemy import text
from .database import engine, SessionLocal, Base
from .models import User, Case, AuditLog, Prediction
from .security import hash_password

logger = logging.getLogger("dermai.db")

def run_migrations_and_seed():
    """
    Ensures SQLite tables have the new columns and seeds default role accounts.
    """
    Base.metadata.create_all(bind=engine)

    # 1. Schema migration for SQLite
    try:
        with engine.connect() as conn:
            # Check users columns
            user_cols = [row[1] for row in conn.execute(text("PRAGMA table_info(users)")).fetchall()]
            if "is_active" not in user_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN is_active BOOLEAN DEFAULT 1 NOT NULL"))
                conn.commit()

            # Check cases columns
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

            # Migrate legacy 'user' role to 'patient'
            conn.execute(text("UPDATE users SET role = 'patient' WHERE role = 'user'"))
            conn.commit()
    except Exception as e:
        logger.warning(f"Migration check warning: {e}")

    # 2. Seed default demo accounts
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
                # Update role if needed
                if existing.role != u["role"]:
                    existing.role = u["role"]
                    db.commit()
                if u["role"] == "patient":
                    patient_user = existing

        # Ensure sample cases exist for demonstration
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

        # Seed initial audit log if empty
        if db.query(AuditLog).count() == 0:
            db.add(AuditLog(
                user_email="admin@dermai.local",
                role="admin",
                action="SYSTEM_INIT",
                details="DermAI multi-role RBAC schema initialized and verified.",
            ))
            db.commit()

    finally:
        db.close()
