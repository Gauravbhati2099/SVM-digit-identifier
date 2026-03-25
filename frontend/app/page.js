"use client";

import { useEffect, useRef, useState } from "react";

const CANVAS_SIZE = 320;
const REQUEST_TIMEOUT_MS = 12000;
const DEFAULT_PREDICT_URL =
  process.env.NEXT_PUBLIC_PREDICT_URL ?? "/api/predict";
const MODEL_DETAILS = [
  {
    label: "Model type",
    value: "Support Vector Machine",
    note: "Good baseline for small grayscale digit images.",
  },
  {
    label: "Kernel",
    value: "RBF kernel",
    note: "Common choice for non-linear handwritten digit separation.",
  },
  {
    label: "Dataset",
    value: "MNIST or custom digit set",
    note: "28 x 28 grayscale digit samples are standard for this task.",
  },
  {
    label: "Input pipeline",
    value: "Canvas image -> resize -> normalize",
    note: "Keeps browser strokes aligned with the backend model input.",
  },
  {
    label: "Accuracy",
    value: "98.0%+ target",
    note: "Replace with your measured validation or test accuracy.",
  },
  {
    label: "Recall",
    value: "Per-class recall",
    note: "Useful for checking whether any digit is missed too often.",
  },
  {
    label: "Classes",
    value: "Digits 0-9",
    note: "The frontend expects probabilities for ten output classes.",
  },
  {
    label: "Serving route",
    value: "/api/predict",
    note: "Next.js proxy route that forwards requests to the FastAPI backend.",
  },
];
const EMPTY_RESULT = {
  predictedDigit: "--",
  confidence: 0,
  probabilities: Array.from({ length: 10 }, (_, digit) => ({
    digit,
    probability: 0,
  })),
};

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function getErrorMessage(error) {
  if (error?.name === "AbortError") {
    return "The backend took too long to respond. Please try again.";
  }

  if (error instanceof TypeError) {
    return "The backend could not be reached. Check whether your FastAPI server is running.";
  }

  if (error instanceof Error) {
    return error.message;
  }

  return "An unexpected issue occurred while contacting the backend.";
}

function isDigitPrediction(value) {
  if (typeof value === "number") {
    return Number.isInteger(value) && value >= 0 && value <= 9;
  }

  if (typeof value === "string") {
    return /^[0-9]$/.test(value.trim());
  }

  return false;
}

function normalizeProbabilityValue(value) {
  const numericValue = Number(value);
  if (!Number.isFinite(numericValue)) return 0;

  if (numericValue <= 1) {
    return clamp(numericValue * 100, 0, 100);
  }

  return clamp(numericValue, 0, 100);
}

function ConfidenceDonut({ confidence }) {
  const radius = 72;
  const circumference = 2 * Math.PI * radius;
  const normalized = clamp(confidence, 0, 100);
  const strokeDashoffset =
    circumference - (normalized / 100) * circumference;

  return (
    <div className="confidence-card">
      <div className="section-heading">
        <span className="section-eyebrow">Model confidence</span>
        <h3>Confidence score</h3>
      </div>
      <div className="donut-wrap">
        <svg
          className="donut-chart"
          viewBox="0 0 180 180"
          role="img"
          aria-label={`Confidence score ${normalized.toFixed(1)} percent`}
        >
          <circle
            className="donut-track"
            cx="90"
            cy="90"
            r={radius}
            fill="none"
          />
          <circle
            className="donut-progress"
            cx="90"
            cy="90"
            r={radius}
            fill="none"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
          />
        </svg>
        <div className="donut-content">
          <strong>{normalized.toFixed(1)}%</strong>
          <span>certainty</span>
        </div>
      </div>
    </div>
  );
}

function ProbabilityBars({ probabilities }) {
  return (
    <div className="probability-card">
      <div className="section-heading">
        <span className="section-eyebrow">Class breakdown</span>
        <h3>Digit probabilities</h3>
      </div>
      <div className="probability-list">
        {probabilities.map((item) => (
          <div className="probability-row" key={item.digit}>
            <span className="digit-label">{item.digit}</span>
            <div className="probability-bar">
              <div
                className="probability-fill"
                style={{ width: `${clamp(item.probability, 0, 100)}%` }}
              />
            </div>
            <span className="probability-value">
              {item.probability.toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function HomePage() {
  const canvasRef = useRef(null);
  const drawingRef = useRef(false);
  const [hasInk, setHasInk] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [status, setStatus] = useState("Draw a digit, then run a prediction.");
  const [result, setResult] = useState(EMPTY_RESULT);
  const [backendState, setBackendState] = useState("idle");

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const context = canvas.getContext("2d");
    if (!context) {
      setStatus("Your browser does not support canvas rendering.");
      return;
    }

    context.fillStyle = "#0a0a0a";
    context.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    context.lineCap = "round";
    context.lineJoin = "round";
    context.strokeStyle = "#f8fafc";
    context.lineWidth = 20;
  }, []);

  useEffect(() => {
    const elements = document.querySelectorAll("[data-reveal]");
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      {
        threshold: 0.16,
      },
    );

    elements.forEach((element) => observer.observe(element));

    return () => observer.disconnect();
  }, []);

  const getPoint = (event) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;

    const rect = canvas.getBoundingClientRect();
    const source =
      "touches" in event && event.touches.length > 0
        ? event.touches[0]
        : "changedTouches" in event && event.changedTouches.length > 0
          ? event.changedTouches[0]
          : event;

    const scaleX = CANVAS_SIZE / rect.width;
    const scaleY = CANVAS_SIZE / rect.height;

    return {
      x: (source.clientX - rect.left) * scaleX,
      y: (source.clientY - rect.top) * scaleY,
    };
  };

  const startDrawing = (event) => {
    event.preventDefault();
    const context = canvasRef.current?.getContext("2d");
    const point = getPoint(event);

    if (!context || !point) return;

    if (backendState === "error") {
      setStatus("You can keep drawing while the backend issue is being resolved.");
    }

    drawingRef.current = true;
    context.beginPath();
    context.moveTo(point.x, point.y);
  };

  const draw = (event) => {
    event.preventDefault();
    if (!drawingRef.current) return;

    const context = canvasRef.current?.getContext("2d");
    const point = getPoint(event);

    if (!context || !point) return;

    context.lineTo(point.x, point.y);
    context.stroke();
    setHasInk(true);
  };

  const stopDrawing = (event) => {
    if (event) event.preventDefault();
    drawingRef.current = false;
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");

    if (!canvas || !context) return;

    context.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    context.fillStyle = "#0a0a0a";
    context.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    context.strokeStyle = "#f8fafc";
    context.lineWidth = 20;
    context.lineCap = "round";
    context.lineJoin = "round";

    setHasInk(false);
    setResult(EMPTY_RESULT);
    setStatus("Canvas cleared. Draw another digit to predict.");
  };

  const buildPayload = () => {
    const canvas = canvasRef.current;
    if (!canvas) return null;

    try {
      return {
        image: canvas.toDataURL("image/png"),
      };
    } catch {
      return null;
    }
  };

  const normalizeResponse = (payload) => {
    if (!payload || typeof payload !== "object") {
      throw new Error("The backend returned an invalid response body.");
    }

    const rawProbabilities = Array.isArray(payload?.probabilities)
      ? payload.probabilities
      : Array.isArray(payload?.scores)
        ? payload.scores
        : [];
    const probabilities = Array.from({ length: 10 }, (_, digit) => {
      const value = rawProbabilities[digit];
      return {
        digit,
        probability: normalizeProbabilityValue(value),
      };
    });

    const rawPrediction =
      payload?.predicted_digit ??
      payload?.predictedDigit ??
      payload?.prediction;
    const predictedDigit = isDigitPrediction(rawPrediction)
      ? String(rawPrediction).trim()
      : "--";
    const confidence = normalizeProbabilityValue(
      payload?.confidence ??
      payload?.confidence_score ??
      (probabilities.length
        ? Math.max(...probabilities.map((item) => item.probability))
        : 0),
    );

    if (predictedDigit === "--" && confidence === 0) {
      throw new Error("The backend response did not include usable prediction data.");
    }

    return {
      predictedDigit,
      confidence,
      probabilities,
    };
  };

  const extractResponseData = async (response) => {
    const contentType = response.headers.get("content-type") ?? "";

    if (!contentType.toLowerCase().includes("application/json")) {
      const preview = (await response.text()).slice(0, 120).trim();
      throw new Error(
        preview
          ? `The backend returned a non-JSON response: ${preview}`
          : "The backend returned a non-JSON response.",
      );
    }

    try {
      return await response.json();
    } catch {
      throw new Error("The backend returned malformed JSON.");
    }
  };

  const predictDigit = async () => {
    if (!hasInk) {
      setStatus("Please draw a digit before sending it to the backend.");
      return;
    }

    const payload = buildPayload();
    if (!payload) {
      setStatus("The canvas could not be read. Please refresh and try again.");
      return;
    }

    setIsPredicting(true);
    setBackendState("loading");
    setStatus("Sending your digit to the FastAPI backend for prediction...");

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const response = await fetch(DEFAULT_PREDICT_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!response.ok) {
        const message =
          response.status >= 500
            ? "The backend is running but returned a server error."
            : "The backend rejected the request.";
        throw new Error(`${message} Status ${response.status}.`);
      }

      const data = await extractResponseData(response);
      const normalized = normalizeResponse(data);

      setResult(normalized);
      setBackendState("ready");
      setStatus("Prediction complete. Review the detected digit and confidence.");
    } catch (error) {
      setBackendState("error");
      setResult(EMPTY_RESULT);
      setStatus(
        `Prediction unavailable. ${getErrorMessage(error)} The drawing canvas remains ready to use.`,
      );
    } finally {
      clearTimeout(timeoutId);
      setIsPredicting(false);
    }
  };

  return (
    <main className="page-shell">
      <section className="hero reveal-up" data-reveal>
        <div className="pixel-orb orb-left" aria-hidden="true" />
        <div className="pixel-orb orb-right" aria-hidden="true" />
        <div className="hero-copy">
          <span className="hero-badge">AI Handwritten Digit Identifier</span>
          <h1 className="hero-title">
            <span>Draw a digit.</span>
            <span>Send it.</span>
            <span>Let the model guess.</span>
          </h1>
          <p>
            This frontend captures handwriting from desktop and mobile, sends it
            to your backend, and presents the prediction with a clean confidence
            view.
          </p>
          <div className={`backend-banner backend-${backendState}`}>
            <span className="backend-dot" />
            <span>
              {backendState === "idle" && "Frontend ready. Waiting for your first prediction."}
              {backendState === "loading" && "Backend request in progress."}
              {backendState === "ready" &&
                `Backend connected at ${DEFAULT_PREDICT_URL}.`}
              {backendState === "error" &&
                `Backend unavailable or invalid at ${DEFAULT_PREDICT_URL}.`}
            </span>
          </div>
          <div className="hero-stats">
            <div className="stat-card reveal-up" data-reveal>
              <span>Canvas size</span>
              <strong>320 x 320</strong>
              <p>
                Square drawing surface tuned for handwritten digit input on both
                phones and desktop screens.
              </p>
              <div className="stat-tags">
                <span>Touch ready</span>
                <span>Mouse ready</span>
              </div>
            </div>
            <div className="stat-card reveal-up" data-reveal>
              <span>Default endpoint</span>
              <strong>/api/predict</strong>
              <p>
                The frontend posts the canvas image to a local proxy route,
                which forwards it to your FastAPI prediction endpoint.
              </p>
              <code className="endpoint-code">{DEFAULT_PREDICT_URL}</code>
            </div>
          </div>
        </div>
      </section>

      <section className="workspace">
        <div className="draw-panel reveal-up" data-reveal>
          <div className="panel-chips" aria-hidden="true">
            <span />
            <span />
            <span />
          </div>
          <div className="panel-heading">
            <div>
              <span className="section-eyebrow">Drawing area</span>
              <h2>Write a handwritten digit</h2>
            </div>
            <p>Supports mouse, touch, and stylus input.</p>
          </div>

          <div className="canvas-frame">
            <canvas
              ref={canvasRef}
              width={CANVAS_SIZE}
              height={CANVAS_SIZE}
              className="digit-canvas"
              onMouseDown={startDrawing}
              onMouseMove={draw}
              onMouseUp={stopDrawing}
              onMouseLeave={stopDrawing}
              onTouchStart={startDrawing}
              onTouchMove={draw}
              onTouchEnd={stopDrawing}
              onTouchCancel={stopDrawing}
            />
          </div>

          <div className="action-row">
            <button type="button" className="ghost-button" onClick={clearCanvas}>
              Clear canvas
            </button>
            <button
              type="button"
              className="primary-button"
              onClick={predictDigit}
              disabled={isPredicting}
            >
              {isPredicting ? "Predicting..." : "Predict digit"}
            </button>
          </div>

          <p className="status-text">{status}</p>
        </div>

        <div className="results-panel">
          <div className="prediction-card reveal-up" data-reveal>
            <div className="section-heading">
              <span className="section-eyebrow">Prediction result</span>
              <h3>Detected number</h3>
            </div>
            <div className="prediction-value">{result.predictedDigit}</div>
            <p className="prediction-note">
              The value above updates after the backend returns a prediction.
            </p>
          </div>

          <div className="reveal-up" data-reveal>
            <ConfidenceDonut confidence={result.confidence} />
          </div>
          <div className="reveal-up" data-reveal>
            <ProbabilityBars probabilities={result.probabilities} />
          </div>
        </div>
      </section>

      <section className="model-details reveal-up" data-reveal>
        <div className="section-heading">
          <div>
            <span className="section-eyebrow">Model details</span>
            <h3>SVM pipeline summary</h3>
          </div>
          <p className="model-details-copy">
            A compact overview of the most important training and evaluation
            details for a handwritten digit classifier.
          </p>
        </div>

        <div className="model-grid">
          {MODEL_DETAILS.map((item) => (
            <article className="model-card" key={item.label}>
              <span>{item.label}</span>
              <strong>{item.value}</strong>
              <p>{item.note}</p>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}
