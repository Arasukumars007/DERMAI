# DermAI – Milestone 2

## 1. Project Overview

DermAI is a research prototype for skin-lesion image classification using deep learning. It uses the PAD-UFES-20 dataset and EfficientNet-B0 to classify images into six categories.

## 2. Dataset

Dataset: PAD-UFES-20

Classes:
- ACK
- BCC
- MEL
- NEV
- SCC
- SEK

Dataset split:
- Training: 1,640 images
- Validation: 329 images
- Testing: 329 images

The dataset was split using patient-disjoint separation to reduce patient-level data leakage.

## 3. Model Development

Baseline model: EfficientNet-B0 pretrained on ImageNet.

Three additional training experiments were conducted:

- Experiment 1: Modified augmentation, label smoothing and AdamW.
- Experiment 2: Staged fine-tuning with a frozen backbone initially.
- Experiment 3: Partial backbone fine-tuning with stronger regularization and augmentation.

## 4. Model Evaluation

| Model | Evaluation | Macro F1 |
|---|---|---:|
| Baseline EfficientNet-B0 | Test | 66.06% |
| Experiment 1 | Test | 60.26% |
| Experiment 2 | Validation | 52.12% |
| Experiment 3 | Validation | 43.05% |

Selected model: Baseline EfficientNet-B0.

The baseline achieved:
- Accuracy: 72.04%
- Macro F1: 66.06%
- Weighted F1: 71.97%

## 5. Backend Integration

- FastAPI backend.
- Image prediction endpoint.
- Prediction storage using SQLite.
- Saved prediction retrieval.
- User authentication and case ownership checks.

## 6. Frontend Integration

- React frontend.
- Patient dashboard.
- Case management.
- Saved AI prediction display.
- Prediction history and charts.

## 7. Important Output Files

- `training/outputs/efficientnet_b0_best.pth`
- `training/outputs/evaluation_summary.json`
- `training/outputs/test_classification_report.csv`
- `training/outputs/test_predictions.csv`
- `training/outputs/confusion_matrix.png`

## 8. Running the Application

Backend (from the backend directory):

```powershell
python -m uvicorn app.main:app --reload
```

Frontend (from the frontend directory):

```powershell
npm run dev
```

Backend URL: http://127.0.0.1:8000

API documentation: http://127.0.0.1:8000/docs

Frontend URL: http://localhost:5173

## 9. Limitations

- The model is an experimental research prototype and is not clinically validated.
- The test set contains only seven MEL examples, limiting confidence in that class's performance estimate.
- Further validation using larger and more diverse datasets is necessary.

## 10. Milestone 2 Outcome

Dataset preparation, baseline model development, three training experiments, model evaluation, model selection, backend integration and frontend integration have been completed.

The baseline EfficientNet-B0 checkpoint is retained as the selected model for the next milestone.