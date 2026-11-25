# DermAI — Milestone 1 Progress Report

## Project objective
Develop a research and decision-support prototype that accepts skin images, performs initial validation and preprocessing, and prepares the application foundation for later deep-learning experiments. It is not an autonomous diagnostic system.

## Dataset inspection
The supplied `metadata.csv` contains 2,298 records and 26 columns. The `diagnostic` column has six codes: BCC (845), ACK (730), NEV (244), SEK (235), SCC (192), and MEL (52). There are 1,373 unique patient IDs and 2,298 unique image IDs. The diagnostic column has no missing values. Twelve metadata fields have 804 missing values each. The associated image files were not supplied alongside the CSV in the inspected upload, so image readability and filename-to-image matching remain to be verified.

## Initial system design
- Frontend: React + Vite
- Backend: FastAPI REST API
- Database: SQLite for immediate local setup; configurable to PostgreSQL
- Image processing: Pillow for image decoding, EXIF orientation correction, RGB conversion and 224×224 resizing/padding
- Authentication: hashed passwords and JWT-based access tokens

## Initial data model
`users` stores account details and a password hash. `cases` stores the owner, case title, notes, uploaded filename, processed filename and processing status.

## Milestone 1 implementation scope
1. Project initialization
2. Metadata EDA and class distribution
3. Initial database schema
4. Registration and login API
5. Case creation/listing
6. Image upload validation
7. Basic image preprocessing

## Known limitations and next actions
- Confirm diagnostic-code meanings using the dataset's official documentation.
- Obtain and verify matching image files.
- Review patient-level leakage and split by patient for future model training.
- Add automated tests and stronger production security before any real deployment.
- No skin disease classifier or clinical risk assessment is included at this milestone.
