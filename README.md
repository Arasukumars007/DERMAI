# DermAI — Multi-Role Skin Image Analysis Using Deep Learning

> **Medical Safety Disclaimer:** DermAI is a **research and educational prototype**. It does not diagnose, treat, or provide medical advice for any skin condition. No trained AI prediction model is currently active — images are preprocessed only to 224×224 RGB tensors. Always consult a qualified dermatologist or healthcare professional for any skin concern.

---

## Overview

DermAI is a full-stack dermatology research platform with **multi-role login flows and role-specific dashboards** supporting five distinct user roles:

1. **Patient / General User (`patient`)**: Personal case management, high-resolution photo upload, automated 224×224 RGB preprocessing inspection, and private archive.
2. **Dermatologist / Clinician (`clinician`)**: Authorized patient case queue, dual-image comparative inspector (original vs. 224×224 tensor), clinical assessment notes, and review status triage.
3. **Medical Researcher (`researcher`)**: Approved dataset catalog, HIPAA Safe Harbor de-identified records (zero PII), cohort analytics, and authorized dataset export.
4. **Data Scientist / ML Engineer (`ml_engineer`)**: Image preprocessing pipeline telemetry (224×224 RGB, Lanczos, [0, 1] normalization), deep learning experiment tracking (MobileNetV3, EfficientNet, ResNet), and evaluation metrics architecture.
5. **Administrator (`admin`)**: User identity management, role assignment, account activation/deactivation controls, upload storage monitoring, and immutable security audit logs.

---

## Five Dedicated Role Portals & Dashboards

| Role | Role Portal Login | Dedicated Dashboard | Workspace Navigation Routes | Primary Responsibilities |
|---|---|---|---|---|
| **Patient** | `/login/patient` | `/patient/dashboard` | `/patient/dashboard`<br/>`/patient/cases`<br/>`/patient/new-analysis`<br/>`/ patient/history`<br/>`/patient/profile`<br/>`/patient/settings` | Personal skin-image cases, direct photo upload, preprocessing status |
| **Clinician** | `/login/clinician` | `/clinician/dashboard` | `/clinician/dashboard`<br/>`/clinician/cases`<br/>`/clinician/review-queue`<br/>`/clinician/history`<br/>`/clinician/profile`<br/>`/clinician/settings` | Authorized patient cases, clinical review tools, diagnostic notes |
| **Researcher** | `/login/researcher` | `/researcher/dashboard` | `/researcher/dashboard`<br/>`/researcher/datasets`<br/>`/researcher/cases`<br/>`/researcher/exports`<br/>`/researcher/profile`<br/>`/researcher/settings` | Approved research datasets, de-identified case records, JSON export |
| **ML Engineer** | `/login/ml-engineer` | `/ml-engineer/dashboard` | `/ml-engineer/dashboard`<br/>`/ml-engineer/pipeline`<br/>`/ml-engineer/datasets`<br/>`/ml-engineer/experiments`<br/>`/ml-engineer/evaluation`<br/>`/ml-engineer/profile`<br/>`/ml-engineer/settings` | Preprocessing telemetry, experiment registry, model metrics roadmap |
| **Administrator** | `/login/admin` | `/admin/dashboard` | `/admin/dashboard`<br/>`/admin/users`<br/>`/admin/cases`<br/>`/admin/audit-logs`<br/>`/admin/storage`<br/>`/admin/profile`<br/>`/admin/settings` | User access control, role assignment, storage monitoring, audit logs |

Universal Role Selection Portal: **`/login`**
404 Fallback: Dedicated **`NotFoundPage`** component with role-aware redirection.

---

## Pre-Seeded Demo Test Accounts

The platform automatically runs migrations and seeds five default demo accounts on startup:

| Role | Email | Password | Sample Jurisdiction / Notes |
|---|---|---|---|
| **Patient** | `patient@dermai.local` | `Patient123!` | Sarah Jenkins (Fitzpatrick Type II) |
| **Clinician** | `clinician@dermai.local` | `Clinician123!` | Dr. Elena Rostova, MD (Dermatologist) |
| **Researcher** | `researcher@dermai.local` | `Researcher123!` | Prof. Marcus Vance, PhD (IRB Lead) |
| **ML Engineer** | `ml@dermai.local` | `MlEngineer123!` | Alex Chen (Lead ML Engineer) |
| **Administrator** | `admin@dermai.local` | `Admin123!` | System Administrator (Governance) |

*Tip: Each login portal includes an **Autofill Demo Credentials** button for instant testing.*

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | React 18, Vite, React Router v7, Lucide Icons |
| **Styling** | Vanilla CSS Design System (Navy Blue, White, Teal) |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, SQLAlchemy ORM |
| **Security** | JWT (python-jose), bcrypt (cost 12), RBAC dependencies |
| **Database** | SQLite with automated migrations (`dermai.db`) |
| **Image Pipeline** | Pillow (EXIF transpose, Lanczos 224×224 RGB padding) |

---

## Quick Start Guide

### 1. Backend Setup

```bash
cd backend

# Create virtual environment (if not already created)
python -m venv .venv

# Activate virtual environment
# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start FastAPI backend
uvicorn app.main:app --reload
```

- API Base: **http://127.0.0.1:8000**
- Swagger Documentation: **http://127.0.0.1:8000/docs**

### 2. Frontend Setup

```bash
cd frontend

# Install node dependencies
npm install

# Start Vite development server
npm run dev
```

- Application URL: **http://localhost:5173**
- Role Selection Portal: **http://localhost:5173/login**

---

## Security & Access Control Architecture

1. **Server-Verified Roles**: The selected login page does **not** grant or determine the user's role. Roles are verified from trusted database records and embedded into signed JWT tokens.
2. **Strict Route Protection**: Non-permitted roles attempting to access protected endpoints receive HTTP 403 Forbidden.
3. **Patient Case Ownership**: Patients can strictly view, upload to, or delete only their own cases (`owner_id` check). Snooping on other patients' cases returns HTTP 403.
4. **Public Admin Registration Prevention**: Public registration endpoint strictly forbids assigning the `admin` role. Administrator accounts must be created by an existing administrator.
5. **Account Deactivation**: Administrators can toggle account status. Deactivated users are blocked with HTTP 403.
6. **De-Identification Protocol**: The `/researcher/cases` endpoint completely strips patient names, emails, and phone numbers, returning de-identified `ANON-CASE-XXXXX` records.
7. **Permanent Audit Trail**: All authentication events, clinical reviews, role assignments, and data exports are recorded in the `audit_logs` table.

---

## API Endpoints Reference

### Authentication & General
- `GET /health`: Health status & service check
- `POST /auth/register`: Public registration (defaults to `patient`; `admin` forbidden)
- `POST /auth/login`: Authenticate and issue JWT token with verified role
- `POST /auth/token`: OAuth2 password bearer token handler
- `GET /auth/me`: Authenticated user profile and verified role
- `POST /auth/quick-login`: 1-click test login for development
- `POST /auth/reset-password`: Functional password reset

### Patient Cases (`patient` role)
- `POST /cases`: Create a new personal skin case
- `GET /cases`: List current user's personal cases
- `GET /cases/{id}`: Retrieve single case (owner check enforced)
- `DELETE /cases/{id}`: Delete personal case & associated image assets
- `POST /cases/{id}/image`: Upload & preprocess mobile skin photograph

### Clinician Workspace (`clinician`, `admin`)
- `GET /clinician/cases`: List authorized patient cases with clinical triage status
- `GET /clinician/cases/{id}`: Retrieve case details for clinical review
- `PATCH /clinician/cases/{id}/review`: Submit clinical notes and update triage status

### Medical Researcher Workspace (`researcher`, `admin`)
- `GET /researcher/datasets`: List approved cohorts & IRB metadata
- `GET /researcher/cases`: Anonymized case records (zero PII)
- `POST /researcher/export`: Export de-identified dataset as JSON (audited)

### ML Engineer Workspace (`ml_engineer`, `admin`)
- `GET /ml/pipeline/status`: Real preprocessing telemetry (224×224 RGB, Lanczos, [0, 1])
- `GET /ml/experiments`: Model experiment registry & candidate backbones
- `GET /ml/metrics`: Evaluation metrics architecture with medical safety notice

### Administrator Workspace (`admin` only)
- `GET /admin/stats`: User counts, role distribution, case stats, system health
- `GET /admin/users`: Search and filter all registered platform users
- `PATCH /admin/users/{id}/role`: Reassign user role
- `PATCH /admin/users/{id}/status`: Activate or deactivate user accounts
- `GET /admin/audit-logs`: Search and inspect security audit logs
- `GET /admin/system-health`: Server telemetry and upload directory storage metrics

---

## Automated Verification Tests

Run the dedicated RBAC and Medical Safety test suite (12/12 passing):

```bash
cd backend
.\.venv\Scripts\python.exe test_rbac_authorization.py
```

Run the full end-to-end integration suite:

```bash
# In the project root (with backend & frontend running):
backend\.venv\Scripts\python.exe automated_test_suite.py
```

---

*DermAI — Medical Research Prototype. Standardized image preprocessing pipeline verified. Not for clinical diagnosis.*
