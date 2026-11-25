
import React, { useState, useEffect } from 'react';
import {
  X, FileText, Image as ImageIcon, Download, Trash2,
  CheckCircle2, AlertTriangle, Scan
} from 'lucide-react';
import { casesApi, aiApi } from '../api';

const CLASS_NAMES = {
  ACK: 'Actinic Keratosis',
  BCC: 'Basal Cell Carcinoma',
  MEL: 'Melanoma',
  NEV: 'Nevus',
  SCC: 'Squamous Cell Carcinoma',
  SEK: 'Seborrheic Keratosis',
};

export default function CaseDetailModal({
  currentCase,
  caseData,
  onClose,
  onCaseDeleted,
  onDelete,
}) {
  const activeCase = currentCase || caseData;
  const deleteCallback = onCaseDeleted || onDelete;

  const [activeTab, setActiveTab] = useState('preprocessed');
  const [deleting, setDeleting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [error, setError] = useState('');

  const [prediction, setPrediction] = useState(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionError, setPredictionError] = useState('');

  // Retrieve the saved AI prediction whenever the inspected case changes.
  useEffect(() => {
    let cancelled = false;

    async function loadPrediction() {
      if (!activeCase?.id) {
        setPrediction(null);
        setPredictionLoading(false);
        return;
      }

      setPredictionLoading(true);
      setPredictionError('');
      setPrediction(null);

      try {
        const result = await aiApi.getPrediction(activeCase.id);

        if (!cancelled) {
          setPrediction(result.prediction || null);
        }
      } catch (err) {
        if (!cancelled) {
          setPredictionError(
            err.message || 'Could not load saved prediction.'
          );
        }
      } finally {
        if (!cancelled) {
          setPredictionLoading(false);
        }
      }
    }

    loadPrediction();

    return () => {
      cancelled = true;
    };
  }, [activeCase?.id]);

  if (!activeCase) return null;

  const rawUrl = activeCase.image_filename
    ? casesApi.getImageUrl(activeCase.image_filename)
    : null;

  const prepUrl = activeCase.processed_filename
    ? casesApi.getImageUrl(activeCase.processed_filename)
    : null;

  const formattedDate = new Date(activeCase.created_at).toLocaleString(
    'en-GB',
    {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    }
  );

  const handleDelete = async () => {
    if (!confirmDelete) {
      setConfirmDelete(true);
      return;
    }

    setDeleting(true);
    setError('');

    try {
      await casesApi.delete(activeCase.id);

      if (deleteCallback) {
        deleteCallback(activeCase.id);
      }

      onClose();
    } catch (err) {
      setError(err.message || 'Failed to delete case.');
      setDeleting(false);
    }
  };

  const formatPercentage = (value) => {
    const number = Number(value);
    if (!Number.isFinite(number)) return '0.00%';

    return `${(number <= 1 ? number * 100 : number).toFixed(2)}%`;
  };

  return (
    <div
      className="modal-overlay"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
    >
      <div
        className="modal-content"
        onClick={(e) => e.stopPropagation()}
        style={{ maxWidth: 720 }}
      >
        {/* Modal Header */}
        <div className="modal-header">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-3)',
            }}
          >
            <div
              style={{
                width: 38,
                height: 38,
                borderRadius: 'var(--radius-md)',
                background: 'var(--color-accent-light)',
                color: 'var(--color-primary)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <Scan size={20} />
            </div>

            <div>
              <h3
                style={{
                  fontSize: 'var(--font-size-base)',
                  fontWeight: 800,
                  margin: 0,
                }}
              >
                {activeCase.title}
              </h3>

              <div
                style={{
                  fontSize: '0.72rem',
                  color: 'var(--color-text-3)',
                  fontFamily: 'var(--font-mono)',
                }}
              >
                CASE #{activeCase.id.toString().padStart(4, '0')} •{' '}
                {formattedDate}
              </div>
            </div>
          </div>

          <button
            className="modal-close"
            onClick={onClose}
            aria-label="Close case detail modal"
          >
            <X size={20} />
          </button>
        </div>

        {/* Modal Body */}
        <div className="modal-body">
          {error && (
            <div
              className="alert alert-error"
              style={{ marginBottom: 'var(--space-4)' }}
            >
              <span>{error}</span>
            </div>
          )}

          {/* Saved AI Prediction Results */}
          <div
            style={{
              marginBottom: 'var(--space-5)',
              padding: 'var(--space-4)',
              border: '1px solid var(--color-border)',
              borderRadius: 'var(--radius-lg)',
              background: 'var(--color-surface)',
            }}
          >
            <h4 style={{ marginTop: 0 }}>
              <Scan size={17} style={{ verticalAlign: 'middle' }} />{' '}
              AI Skin Image Analysis
            </h4>

            {predictionLoading && (
              <p>Loading saved AI prediction...</p>
            )}

            {predictionError && (
              <div className="alert alert-warning">
                <AlertTriangle size={18} />
                <span>{predictionError}</span>
              </div>
            )}

            {!predictionLoading &&
              !predictionError &&
              !prediction && (
                <div className="alert alert-warning">
                  <AlertTriangle size={18} />
                  <span>
                    No saved AI prediction is available for this case.
                  </span>
                </div>
              )}

            {prediction && (
              <>
                <div
                  style={{
                    padding: 'var(--space-4)',
                    background: 'var(--color-surface-subtle)',
                    borderRadius: 'var(--radius-md)',
                    marginBottom: 'var(--space-4)',
                  }}
                >
                  <div
                    style={{
                      fontSize: '0.7rem',
                      fontWeight: 700,
                      color: 'var(--color-text-3)',
                      textTransform: 'uppercase',
                    }}
                  >
                    Predicted Class
                  </div>

                  <h2 style={{ margin: '8px 0' }}>
                    {CLASS_NAMES[prediction.predicted_class] ||
                      prediction.predicted_class}
                  </h2>

                  <strong>
                    Model Confidence: {formatPercentage(prediction.confidence)}
                  </strong>
                </div>

                <h4>Class Probability Distribution</h4>

                {Object.entries(
                  prediction.class_probabilities || {}
                ).map(([className, probability]) => {
                  const value = Number(probability);
                  const percentage =
                    value <= 1 ? value * 100 : value;

                  return (
                    <div
                      key={className}
                      style={{ marginBottom: 12 }}
                    >
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          fontSize: '0.82rem',
                          marginBottom: 5,
                        }}
                      >
                        <strong>
                          {CLASS_NAMES[className] || className}
                        </strong>
                        <span>{formatPercentage(probability)}</span>
                      </div>

                      <div
                        style={{
                          height: 9,
                          background: 'var(--color-border)',
                          borderRadius: 10,
                          overflow: 'hidden',
                        }}
                      >
                        <div
                          style={{
                            width: `${Math.max(
                              0,
                              Math.min(100, percentage)
                            )}%`,
                            height: '100%',
                            background: 'var(--color-primary)',
                            borderRadius: 10,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}

                <div
                  style={{
                    marginTop: 16,
                    fontSize: '0.78rem',
                    color: 'var(--color-text-3)',
                  }}
                >
                  <p>
                    <strong>Model:</strong>{' '}
                    {prediction.model_name || 'EfficientNet-B0'}
                  </p>

                  <p>
                    <strong>Prediction date:</strong>{' '}
                    {new Date(prediction.created_at).toLocaleString()}
                  </p>

                  <p>
                    <strong>Prediction ID:</strong>{' '}
                    {prediction.prediction_id}
                  </p>
                </div>
              </>
            )}

            <div
              className="alert alert-warning"
              style={{ marginTop: 16 }}
            >
              <AlertTriangle size={18} />
              <span>
                Research prototype only. This prediction is not a
                clinical diagnosis. Model confidence is not a clinical
                probability. Consult a qualified dermatologist.
              </span>
            </div>
          </div>

          {/* Image Inspection Tabs */}
          {(rawUrl || prepUrl) ? (
            <div style={{ marginBottom: 'var(--space-6)' }}>
              <div
                style={{
                  display: 'flex',
                  gap: 'var(--space-2)',
                  background: 'var(--color-surface-subtle)',
                  padding: '4px',
                  borderRadius: 'var(--radius-md)',
                  marginBottom: 'var(--space-4)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <button
                  type="button"
                  className={`btn btn-sm ${
                    activeTab === 'preprocessed'
                      ? 'btn-primary'
                      : 'btn-ghost'
                  }`}
                  style={{ flex: 1 }}
                  onClick={() => setActiveTab('preprocessed')}
                  disabled={!prepUrl}
                >
                  <Scan size={14} /> 224×224 Preprocessed Canvas
                </button>

                <button
                  type="button"
                  className={`btn btn-sm ${
                    activeTab === 'original'
                      ? 'btn-primary'
                      : 'btn-ghost'
                  }`}
                  style={{ flex: 1 }}
                  onClick={() => setActiveTab('original')}
                  disabled={!rawUrl}
                >
                  <ImageIcon size={14} /> Original Mobile Upload
                </button>
              </div>

              {/* Image Stage Container */}
              <div
                style={{
                  position: 'relative',
                  background: '#09261d',
                  borderRadius: 'var(--radius-xl)',
                  overflow: 'hidden',
                  padding: 'var(--space-4)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  minHeight: 280,
                  border: '1px solid rgba(16, 185, 129, 0.25)',
                }}
              >
                {activeTab === 'preprocessed' && prepUrl ? (
                  <div style={{ textAlign: 'center' }}>
                    <div
                      style={{
                        width: 224,
                        height: 224,
                        margin: '0 auto',
                        boxShadow: '0 0 25px rgba(16, 185, 129, 0.35)',
                        border: '2px solid #10b981',
                        borderRadius: 'var(--radius)',
                        overflow: 'hidden',
                        background: '#ffffff',
                      }}
                    >
                      <img
                        src={prepUrl}
                        alt={`Preprocessed canvas for ${activeCase.title}`}
                        style={{
                          width: '100%',
                          height: '100%',
                          objectFit: 'contain',
                        }}
                      />
                    </div>

                    <div
                      style={{
                        marginTop: 'var(--space-3)',
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.72rem',
                        color: '#6ee7b7',
                      }}
                    >
                      224 × 224 • RGB • Lanczos Normalised PNG
                    </div>
                  </div>
                ) : rawUrl ? (
                  <div
                    style={{
                      textAlign: 'center',
                      maxWidth: '100%',
                    }}
                  >
                    <img
                      src={rawUrl}
                      alt={`Original upload for ${activeCase.title}`}
                      style={{
                        maxHeight: 280,
                        maxWidth: '100%',
                        objectFit: 'contain',
                        borderRadius: 'var(--radius)',
                        boxShadow: 'var(--shadow-md)',
                      }}
                    />

                    <div
                      style={{
                        marginTop: 'var(--space-3)',
                        fontSize: '0.72rem',
                        color: 'rgba(255, 255, 255, 0.7)',
                      }}
                    >
                      Raw capture: {activeCase.image_filename}
                    </div>
                  </div>
                ) : null}
              </div>
            </div>
          ) : (
            <div
              className="empty-state"
              style={{ padding: 'var(--space-8) 0' }}
            >
              <div className="empty-state-icon">
                <ImageIcon size={28} />
              </div>
              <h4>No image attached</h4>
              <p>
                This case record was created without an associated skin
                photograph.
              </p>
            </div>
          )}

          {/* Case Metadata & Notes */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: 'var(--space-4)',
              marginBottom: 'var(--space-5)',
            }}
          >
            <div
              style={{
                background: 'var(--color-surface-subtle)',
                border: '1px solid var(--color-border)',
                borderRadius: 'var(--radius-lg)',
                padding: 'var(--space-4)',
              }}
            >
              <div
                style={{
                  fontSize: '0.7rem',
                  color: 'var(--color-text-3)',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  marginBottom: '4px',
                }}
              >
                Processing State
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 'var(--space-2)',
                }}
              >
                {activeCase.processed_filename ? (
                  <span className="badge badge-green">
                    <CheckCircle2 size={12} /> Preprocessed (224×224)
                  </span>
                ) : activeCase.image_filename ? (
                  <span className="badge badge-yellow">
                    Uploaded (Pending)
                  </span>
                ) : (
                  <span className="badge badge-gray">No Image</span>
                )}
              </div>
            </div>

            <div
              style={{
                background: 'var(--color-surface-subtle)',
                border: '1px solid var(--color-border)',
                borderRadius: 'var(--radius-lg)',
                padding: 'var(--space-4)',
              }}
            >
              <div
                style={{
                  fontSize: '0.7rem',
                  color: 'var(--color-text-3)',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  marginBottom: '4px',
                }}
              >
                Pipeline Security
              </div>

              <div
                style={{
                  fontSize: 'var(--font-size-xs)',
                  fontWeight: 600,
                  color: 'var(--color-primary)',
                }}
              >
                Isolated Storage • Private Owner Access
              </div>
            </div>
          </div>

          {/* Research / Patient Notes */}
          <div
            style={{
              background: '#ffffff',
              border: '1px solid var(--color-border)',
              borderRadius: 'var(--radius-lg)',
              padding: 'var(--space-4)',
            }}
          >
            <div
              style={{
                fontSize: '0.72rem',
                color: 'var(--color-text-3)',
                fontWeight: 700,
                textTransform: 'uppercase',
                marginBottom: '6px',
                display: 'flex',
                alignItems: 'center',
                gap: '4px',
              }}
            >
              <FileText size={14} /> Case Notes &amp; Observations
            </div>

            <div
              style={{
                fontSize: 'var(--font-size-sm)',
                color: activeCase.notes
                  ? 'var(--color-text)'
                  : 'var(--color-text-muted)',
                lineHeight: 1.6,
              }}
            >
              {activeCase.notes ||
                'No research notes were recorded for this case.'}
            </div>
          </div>
        </div>

        {/* Modal Footer */}
        <div className="modal-footer">
          {prepUrl && (
            <a
              href={prepUrl}
              download={`${activeCase.title.replace(
                /[^a-zA-Z0-9]/g,
                '_'
              )}_224x224.png`}
              className="btn btn-secondary btn-sm"
              target="_blank"
              rel="noopener noreferrer"
            >
              <Download size={14} /> Download 224×224 Image
            </a>
          )}

          <button
            type="button"
            className="btn btn-danger btn-sm"
            onClick={handleDelete}
            disabled={deleting}
          >
            <Trash2 size={14} />
            {confirmDelete
              ? 'Click again to confirm delete'
              : 'Delete Case'}
          </button>

          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
