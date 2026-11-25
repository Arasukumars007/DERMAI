FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/requirements.docker.txt /app/backend/requirements.docker.txt

RUN python -m pip install --upgrade pip && \
    python -m pip install -r /app/backend/requirements.docker.txt

COPY backend/app /app/backend/app

RUN mkdir -p /app/backend/uploads \
    /app/training/outputs \
    /app/data

WORKDIR /app/backend

ENV DATABASE_URL=sqlite:////app/data/dermai.db
ENV UPLOAD_DIR=/app/backend/uploads

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
