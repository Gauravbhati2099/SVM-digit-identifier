# Backend Training

This folder contains the MNIST SVM training pipeline and an inference helper that can be reused inside a FastAPI backend.

## Files

- `train_svm.py`: downloads MNIST, preprocesses images, trains an SVM pipeline, prints metrics, and saves the model
- `inference.py`: loads the saved model and preprocesses incoming image bytes for prediction
- `app.py`: minimal FastAPI server that exposes `/health` and `/predict`
- `requirements.txt`: Python dependencies for training and serving

## Environment Variables

The backend supports configurable CORS for deployment:

```env
ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,https://your-frontend.vercel.app
```

## Train The Model

```bash
python backend/train_svm.py
```

Useful options:

```bash
python backend/train_svm.py --train-samples 60000 --test-samples 10000 --components 80
```

Artifacts are saved in `backend/artifacts/`.

## FastAPI Reuse

Start the backend after training:

```bash
uvicorn backend.app:app --reload
```

For hosted deployments, bind to the platform port if needed:

```bash
uvicorn backend.app:app --host 0.0.0.0 --port $PORT
```

`inference.py` is designed so a FastAPI route can:

1. load the saved `joblib` model once at startup
2. decode the incoming image bytes
3. call `predict_digit(model, image_bytes)`
4. return the prediction JSON directly

## Split Deployment

Recommended production setup:

1. Deploy `frontend/` to Vercel.
2. Deploy the backend service to Render, Railway, Fly.io, EC2, or another Python host.
3. Train the model before deployment or make sure `backend/artifacts/mnist_svm_pipeline.joblib` is present on the backend host.
4. Set `ALLOWED_ORIGINS` on the backend to include your Vercel domain.
5. Set `BACKEND_PREDICT_URL` on Vercel to your public backend endpoint, for example `https://your-backend.onrender.com/predict`.

Example backend health URL:

```text
https://your-backend.onrender.com/health
```
