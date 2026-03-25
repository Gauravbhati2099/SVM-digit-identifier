const DEFAULT_BACKEND_PREDICT_URL = "http://127.0.0.1:8000/predict";

function getBackendPredictUrl() {
  return (
    process.env.BACKEND_PREDICT_URL ??
    process.env.NEXT_PUBLIC_PREDICT_URL ??
    DEFAULT_BACKEND_PREDICT_URL
  );
}

export async function POST(request) {
  let payload;

  try {
    payload = await request.json();
  } catch {
    return Response.json(
      { detail: "Invalid JSON body sent to the frontend proxy route." },
      { status: 400 },
    );
  }

  try {
    const backendResponse = await fetch(getBackendPredictUrl(), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
      cache: "no-store",
    });

    const contentType = backendResponse.headers.get("content-type") ?? "";
    const responseBody = contentType.toLowerCase().includes("application/json")
      ? await backendResponse.json()
      : { detail: await backendResponse.text() };

    return Response.json(responseBody, {
      status: backendResponse.status,
    });
  } catch {
    return Response.json(
      {
        detail:
          "The frontend proxy could not reach the FastAPI backend. Make sure the backend server is running.",
      },
      { status: 502 },
    );
  }
}
