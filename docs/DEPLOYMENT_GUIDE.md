# DermAI — Deployment Guide (Local Docker & Free Cloud: Render + Vercel)

> **Medical Safety Disclaimer:** DermAI is a **research, screening, and clinical decision-support prototype**. It is **not** an autonomous medical diagnosis system or certified clinical device. On free hosting without external persistent storage, deploy strictly as a **temporary research demonstration using approved sample images only**.

---

## 1. Local Docker Architecture & Services

DermAI runs via Docker Compose using two application containers on an internal bridge network (`dermai-network`):

| Service | Container | Port Binding | Base / Build |
|---|---|---|---|
| **Backend API** | `dermai-backend` | `127.0.0.1:8000` -> `${PORT:-8000}` | `backend/Dockerfile` (`python:3.13-slim`, Uvicorn `--workers 1`) |
| **Frontend SPA** | `dermai-frontend` | `127.0.0.1:8080` -> `80` | `frontend/Dockerfile` (`node:20-alpine` -> `nginx:alpine`) |

### Preserved Local Compose Overlays
- `docker-compose.yml`: Core backend and frontend services (`./backend/uploads`, SQLite volume/bind, `.env.docker`).
- `docker-compose.recovery.yml`: Recovery/preserved checkpoint and DB overlay (`./docker_recovery/data`, `./docker_recovery/uploads`).
- `docker-compose.dataset.yml`: Read-only mount for local PAD-UFES-20 dataset metadata and extracted images.

> **Important:** Do **not** run `docker compose down -v` if you want to preserve local database records or uploaded images.

---

## 2. Free Cloud Deployment Architecture (Render + Vercel)

### Backend — Render Web Service (`render.yaml` + `backend/Dockerfile`)
- **Runtime / Plan:** Docker (`./backend/Dockerfile`, context `.`), **Free Plan** (`512 MB` RAM limit, ephemeral disk).
- **Start Command:** Configured in `backend/Dockerfile` as `python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1` with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`.
- **Health Check (`/health`):** Returns HTTP `200` (`"status": "ok"`, `"api_ready": true`) whenever the FastAPI server is healthy, while reporting AI readiness separately (`"model_ready": bool`, `"model_readiness": "loaded" | "ready_on_disk" | "remote_configured" | "checkpoint_missing"`).
- **Model Checkpoint Delivery (`backend/app/ai_model.py`):** Because `*.pth` weights are excluded from GitHub, configure `MODEL_CHECKPOINT_URL=https://huggingface.co/arasukumar/dermai-efficientnet-b0/resolve/main/efficientnet_b0_best.pth` and secret `HF_TOKEN=<your-fine-grained-hf-read-token>` on Render. On first `/predict` or `/ai/gradcam`, `_ensure_checkpoint()` validates HTTPS, attaches `Authorization: Bearer <HF_TOKEN>` **only** to `huggingface.co` (explicitly stripped across cross-origin CDN/storage redirects via `_TrustedOriginRedirectHandler`), enforces a `60s` timeout and `100 MB` streaming cap, verifies the mandatory 64-hex **SHA-256** digest (`9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe`), and writes atomically via `.pth.tmp -> .pth`.
- **Upload & Demo Restrictions (`APP_ENV=production`):** Image uploads across `/cases/{id}/image`, `/predict`, and `/ai/gradcam` enforce a strict `10 MB` size cap, JPEG/PNG/WEBP Pillow integrity verification, and `64..8192 px` resolution bounds. Demo accounts are not seeded, researcher unapproved `/uploads` access returns `403`, and `/auth/quick-login` & `/auth/reset-password` stay disabled (`403`). Use strictly approved demonstration sample images when running on free ephemeral storage.

### Frontend — Vercel Static SPA (`frontend/vercel.json` & root `vercel.json`)
- **Recommended Root Directory:** `frontend` (Framework Preset: `Vite`, Build Command: `npm run build`, Output Directory: `dist`).
- **SPA Routing:** `rewrites` route `/(.*)` -> `/index.html` so direct links (`/login/patient`, `/patient/dashboard`, etc.) resolve cleanly.
- **Required Env Vars:** `VITE_API_URL=https://<your-render-service>.onrender.com`, `VITE_GOOGLE_CLIENT_ID` (optional).
- **Production Demo Guard:** Hardcoded demo passwords, autofill buttons, 1-click demo login, and demo role-switcher UI are automatically stripped/disabled in production (`import.meta.env.DEV === false`).

---

## 3. Measured Backend RAM & Render 512 MB Assessment

Measured in an isolated Python 3.13 single-worker process (`WorkingSet` RSS & `PeakWorkingSet`):

| Stage | RSS (MB) | Peak RSS (MB) | Private Commit (MB) |
|---|---:|---:|---:|
| Base Python Interpreter | `18.73 MB` | `18.73 MB` | `13.50 MB` |
| FastAPI Startup + `ai_model`/`scipy` imports | `337.22 MB` | `337.22 MB` | `510.36 MB` |
| Upload + IQA + Lesion Localization | `344.38 MB` | `355.67 MB` | `516.38 MB` |
| First `POST /predict` (`EfficientNet-B0`) | `390.36 MB` | `391.46 MB` | `609.11 MB` |
| First `POST /ai/gradcam` | `403.39 MB` | **`487.15 MB`** | `645.44 MB` |

- **Verdict:** **Tight / Borderline on Render Free (512 MB).** Steady-state RSS sits at `~406 MB`, but first Grad-CAM spikes to **`487.15 MB` Peak RSS** (~`25 MB` headroom). Enforcing `--workers 1`, `OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, and single-model `EfficientNet-B0` is **mandatory**; concurrent Grad-CAM requests or Linux virtual memory limits can still trigger cgroup OOM on Free Tier.

---

## 4. Database, Storage & Production Environment Checklist

- **Free Database/Storage Reality:** Render Free Web Services use **ephemeral container storage** (reset on redeploy or sleep/restart).
  - *Temporary Research Demo Mode:* Default `DATABASE_URL=sqlite:////app/data/dermai.db` and `UPLOAD_DIR=/app/backend/uploads` work per container lifecycle for temporary approved-sample demos (never upload private patient images).
  - *Persistent Upgrade Path:* Point `DATABASE_URL` to a free managed PostgreSQL instance (`postgresql://...` or `postgres://...`, normalized in `database.py`; `psycopg2-binary==2.9.13` pinned in `backend/requirements.docker.txt`) — `init_db.py` skips SQLite `PRAGMA` statements automatically on non-SQLite dialects — and upgrade `UPLOAD_DIR` to external object storage (S3/R2) if long-term image retention is needed.
- **Mandatory Render Backend Env Vars (`APP_ENV=production`):**
  - `APP_ENV=production`
  - `SECRET_KEY` -> `>= 64`-character random string with `>= 16` distinct characters (enforced by `security.py`)
  - `ADMIN_EMAIL` -> initial administrator email (created at startup)
  - `ADMIN_PASSWORD` -> `16..72` character strong password (enforced by `init_db.py`)
  - `CORS_ORIGINS` -> exact Vercel origin (e.g., `https://dermai-app.vercel.app`)
  - `MODEL_CHECKPOINT_URL=https://huggingface.co/arasukumar/dermai-efficientnet-b0/resolve/main/efficientnet_b0_best.pth`
  - `HF_TOKEN` -> fine-grained Hugging Face read token (`dermai-render`; entered directly as a secret env var on Render, never committed)
  - `MODEL_CHECKPOINT_SHA256=9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe`
