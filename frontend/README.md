# SVM Digit Identifier Frontend

A responsive Next.js frontend for a handwritten digit recognition project. Users can draw a digit on a canvas, send it to a FastAPI backend, and view the predicted digit with confidence and class probabilities.

## Features

- responsive canvas for desktop, Android, and touch devices
- dark retro pixel-inspired UI using a teal four-color palette
- clear canvas and predict actions
- prediction result panel
- donut-style confidence chart
- probability bars for digits `0-9`
- backend connection status banner
- resilient handling for backend failures and invalid responses
- compact model details section for SVM pipeline summary
- lightweight scroll reveal animation

## Tech Stack

- Next.js 16
- React
- App Router
- plain CSS in [app/globals.css](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/frontend/app/globals.css)

## Project Structure

```text
frontend/
├── app/
│   ├── globals.css
│   ├── layout.js
│   └── page.js
├── BACKEND_CONNECTION.md
├── jsconfig.json
├── next.config.mjs
├── package.json
└── README.md
```

## Setup

Install dependencies:

```bash
npm install
```

Run the development server:

```bash
npm run dev
```

Build for production:

```bash
npm run build
```

Start the production server:

```bash
npm run start
```

## Environment Variables

Create `.env.local` if you want to override the default backend route:

```env
BACKEND_PREDICT_URL=http://127.0.0.1:8000/predict
```

The frontend calls `/api/predict` in the browser, and the Next.js proxy route forwards the request to the FastAPI backend.

## Important Frontend Constants

Defined in [app/page.js](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/frontend/app/page.js):

- `CANVAS_SIZE = 320`
- `REQUEST_TIMEOUT_MS = 12000`
- `DEFAULT_PREDICT_URL`
- `MODEL_DETAILS`
- `EMPTY_RESULT`

## Request Format

The frontend sends a `POST` request with JSON:

```json
{
  "image": "data:image/png;base64,..."
}
```

## Supported Response Format

Prediction field:

- `predicted_digit`
- `predictedDigit`
- `prediction`

Confidence field:

- `confidence`
- `confidence_score`

Probability field:

- `probabilities` as an array of 10 numeric values

Example:

```json
{
  "predicted_digit": 4,
  "confidence": 97.2,
  "probabilities": [0.1, 0.2, 0.3, 0.4, 97.2, 0.5, 0.3, 0.2, 0.4, 0.4]
}
```

## Backend Integration

This frontend is designed for a FastAPI backend.

Essential backend tasks:

1. Accept the canvas image from the frontend.
2. Decode the base64 PNG.
3. Preprocess it into the SVM input format.
4. Run prediction and probability scoring.
5. Return structured JSON for the frontend.

Detailed backend integration notes are in [BACKEND_CONNECTION.md](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/frontend/BACKEND_CONNECTION.md).

The proxy route is implemented in [app/api/predict/route.js](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/frontend/app/api/predict/route.js).

## UI Sections

- Hero section with project introduction and backend status
- Drawing panel with interactive canvas
- Prediction result card
- Donut confidence chart
- Probability breakdown area
- Model details summary section

## SVM Model Details Included in the UI

The bottom documentation panel summarizes:

- model type
- kernel
- dataset
- input pipeline
- accuracy target
- recall reference
- class count
- serving route

These values are currently hardcoded and can later be made dynamic from the backend.

## Error Handling

The frontend gracefully handles:

- missing backend
- request timeout
- malformed JSON
- non-JSON responses
- server-side errors
- invalid prediction payloads

If prediction fails, the UI still loads and the canvas stays functional.

## Scripts

Defined in [package.json](c:/Users/gaura/Desktop/Projects/SVM-digit-identifier/frontend/package.json):

- `npm run dev`
- `npm run build`
- `npm run start`

## Notes for GitHub

- Backend is not included in this frontend folder.
- The app is ready to connect to FastAPI through `BACKEND_PREDICT_URL`.
- If you publish screenshots or demos, mention that the backend response format should include predicted digit, confidence, and probabilities.
