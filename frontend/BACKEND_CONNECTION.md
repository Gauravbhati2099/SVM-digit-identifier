# Backend Connection Guide

This frontend is already prepared to connect to a FastAPI backend for handwritten digit prediction.

## Frontend Endpoint

The frontend sends prediction requests to:

- `/api/predict` in the browser
- that proxy forwards to `BACKEND_PREDICT_URL` if defined
- otherwise it forwards to `http://127.0.0.1:8000/predict`

This flow is configured in [app/page.js](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/frontend/app/page.js) and [app/api/predict/route.js](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/frontend/app/api/predict/route.js).

## Environment Variable

Create a local environment file:

```env
BACKEND_PREDICT_URL=http://127.0.0.1:8000/predict
```

Recommended file:

- `.env.local`

For Vercel production, set the same variable in the Vercel dashboard and point it to your public backend URL:

```env
BACKEND_PREDICT_URL=https://your-backend.onrender.com/predict
```

## Request Payload

When the user clicks `Predict digit`, the frontend sends JSON like this to the local proxy route:

```json
{
  "image": "data:image/png;base64,iVBORw0KGgoAAA..."
}
```

Notes:

- `image` is a PNG data URL generated from the canvas.
- Your backend should strip the `data:image/png;base64,` prefix before decoding.

## Expected Backend Response

The frontend accepts any of these prediction keys:

- `predicted_digit`
- `predictedDigit`
- `prediction`

The frontend accepts either of these confidence keys:

- `confidence`
- `confidence_score`

Probability output should be an array of 10 numbers for digits `0-9`.

Recommended response shape:

```json
{
  "predicted_digit": 7,
  "confidence": 93.4,
  "probabilities": [0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.5, 93.4, 1.1, 0.5]
}
```

## FastAPI Example

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import base64

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    image: str


@app.post("/predict")
def predict_digit(payload: PredictRequest):
    image_data = payload.image

    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    image_bytes = base64.b64decode(image_data)

    # Convert image_bytes to grayscale image
    # Resize to the model input size, for example 28x28
    # Normalize pixel values
    # Run SVM inference
    # Build probabilities for 10 classes

    return {
        "predicted_digit": 7,
        "confidence": 93.4,
        "probabilities": [0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.5, 93.4, 1.1, 0.5],
    }
```

## Backend Responsibilities

Your FastAPI backend should:

1. Accept a base64 PNG string from the frontend.
2. Decode the image safely.
3. Convert the drawing to the size expected by your SVM.
4. Normalize and flatten the image if your model requires it.
5. Return the predicted digit, confidence score, and optional class probabilities.

## Error Handling Already Supported by the Frontend

The frontend is resilient to:

- backend offline or unreachable
- timeout responses
- non-JSON responses
- malformed JSON
- invalid response payloads
- server errors such as `500`

If the backend fails, the UI still loads and the canvas remains usable.

## Local Run Flow

1. Start FastAPI on port `8000`.
2. Set `BACKEND_PREDICT_URL` if needed.
3. Start the frontend with:

```bash
npm run dev
```

4. Open:

```text
http://localhost:3000
```

## Important Frontend Constants

These are currently defined in [app/page.js](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/frontend/app/page.js):

- `CANVAS_SIZE = 320`
- `REQUEST_TIMEOUT_MS = 12000`
- `DEFAULT_PREDICT_URL = process.env.NEXT_PUBLIC_PREDICT_URL ?? "/api/predict"`

## Deployment Setup

Frontend on Vercel:

1. Import the `frontend` project into Vercel.
2. Set the root directory to `frontend` if needed.
3. Add `BACKEND_PREDICT_URL=https://your-backend-host/predict` in Vercel environment variables.
4. Redeploy after saving the variable.

Backend on Render, Railway, Fly.io, EC2, or similar:

1. Install dependencies from [requirements.txt](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/backend/requirements.txt).
2. Make sure [mnist_svm_pipeline.joblib](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/backend/artifacts/mnist_svm_pipeline.joblib) exists on the server.
3. Start the app with `uvicorn backend.app:app --host 0.0.0.0 --port $PORT`.
4. Set `ALLOWED_ORIGINS` to include your Vercel URL, for example `https://your-frontend.vercel.app`.

After deployment, verify:

- frontend proxy route responds through the UI
- backend health endpoint returns `{"status":"ok"}`
- `/predict` returns JSON with `predicted_digit`, `confidence`, and `probabilities`
