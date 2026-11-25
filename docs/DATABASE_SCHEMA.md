# DermAI initial database schema — Milestone 1

## users
- `id` — primary key
- `email` — unique, required
- `full_name` — required
- `hashed_password` — required; never store a plain-text password
- `role` — defaults to `user`
- `created_at` — account creation timestamp

## cases
- `id` — primary key
- `title` — required case label
- `notes` — optional notes; avoid identifiable health information in student demos
- `image_filename` — stored image filename
- `processed_filename` — preprocessed image filename
- `image_quality_status` — starts as `not_assessed`
- `created_at` — case creation timestamp
- `owner_id` — foreign key to `users.id`

Relationship: one user can own many cases; each case belongs to one user.

## Later milestone additions
Add model version, prediction, confidence, segmentation-mask path, explainability-map path and report fields only when those components are implemented. Avoid representing a model prediction as a confirmed diagnosis.
