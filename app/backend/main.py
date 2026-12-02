import io
import os
from typing import Any, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from PIL import Image

load_dotenv()

app = FastAPI(title="DemandAura Retail Checkout Workflow API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your DemandAura frontend URL(s) in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
WORKSPACE_NAME = os.getenv("ROBOFLOW_WORKSPACE_NAME", "srivatsavas-workspace-2qctq")
WORKFLOW_ID = os.getenv("ROBOFLOW_WORKFLOW_ID", "retail-checkout-indian")
IMAGE_INPUT_KEY = os.getenv("ROBOFLOW_IMAGE_INPUT_KEY", "image")

if not ROBOFLOW_API_KEY:
    raise RuntimeError("Missing ROBOFLOW_API_KEY. Add it to your .env file or environment variables.")

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=ROBOFLOW_API_KEY,
).configure(
    InferenceConfiguration(
        api_key_transport="header"
    )
)


def extract_detections(payload: Any, min_confidence: float = 0.0) -> list[dict[str, Any]]:
    """Recursively collect object detection prediction items from nested workflow output."""
    found: list[dict[str, Any]] = []

    if isinstance(payload, dict):
        if {"class", "confidence"}.issubset(payload.keys()) and (
            {"x", "y", "width", "height"}.issubset(payload.keys())
            or {"x_min", "y_min", "x_max", "y_max"}.issubset(payload.keys())
        ):
            conf = float(payload.get("confidence", 0.0))
            if conf >= min_confidence:
                found.append(payload)
        for value in payload.values():
            found.extend(extract_detections(value, min_confidence=min_confidence))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(extract_detections(item, min_confidence=min_confidence))

    return found


@app.get("/", response_class=HTMLResponse)
def drag_and_drop_tester():
    """Drag-and-drop / file-picker UI with canvas bounding boxes, labels & confidence %."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DemandAura — Retail Checkout Detection Tester</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 920px; margin: 32px auto; padding: 0 16px; color: #1f2937; }
    .dropzone {
      border: 2px dashed #6366f1; border-radius: 12px; padding: 32px; text-align: center;
      background: #f8fafc; cursor: pointer; transition: background 0.15s ease;
    }
    .dropzone.dragover { background: #eef2ff; border-color: #4338ca; }
    .controls { display: flex; gap: 16px; align-items: center; margin: 16px 0; flex-wrap: wrap; }
    button {
      background: #4f46e5; color: #fff; border: none; padding: 10px 18px;
      border-radius: 8px; cursor: pointer; font-weight: 600;
    }
    button:disabled { background: #9ca3af; cursor: not-allowed; }
    .canvas-wrap { margin-top: 16px; max-width: 100%; }
    #resultCanvas { max-width: 100%; height: auto; display: block; border-radius: 8px; border: 1px solid #e5e7eb; }
    pre { background: #111827; color: #f9fafb; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 13px; }
  </style>
</head>
<body>
  <h2>Retail Checkout Object Detection Tester</h2>
  <p>Drag &amp; drop an image or pick a file to see bounding boxes, labels, and confidence scores.</p>

  <div id="dropzone" class="dropzone">
    <p id="dropText">Drag &amp; drop an image here, or click to choose a file</p>
    <input type="file" id="fileInput" accept="image/*" hidden />
  </div>

  <div class="controls">
    <label>
      Min Confidence:
      <input type="number" id="confInput" value="0.35" min="0" max="1" step="0.05" style="width: 75px;" />
    </label>
    <label>
      <input type="checkbox" id="cacheInput" checked /> Use Cache
    </label>
    <button id="runBtn" disabled>Run Detection</button>
  </div>

  <div class="canvas-wrap" id="canvasWrap" style="display:none;">
    <canvas id="resultCanvas"></canvas>
  </div>

  <h3>Summary &amp; JSON Response</h3>
  <pre id="output">No inference run yet.</pre>

  <script>
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const dropText = document.getElementById("dropText");
    const runBtn = document.getElementById("runBtn");
    const canvasWrap = document.getElementById("canvasWrap");
    const canvas = document.getElementById("resultCanvas");
    const ctx = canvas.getContext("2d");
    const output = document.getElementById("output");
    const confInput = document.getElementById("confInput");
    const cacheInput = document.getElementById("cacheInput");

    const PALETTE = ["#ef4444", "#10b981", "#3b82f6", "#f59e0b", "#8b5cf6", "#ec4899"];
    let selectedFile = null;
    let loadedImage = null;
    let latestDetections = [];
    let latestImageSize = null;

    function colorForClass(label, classId = 0) {
      const idx = Math.abs(Number.isFinite(classId) ? classId : [...label].reduce((a, c) => a + c.charCodeAt(0), 0));
      return PALETTE[idx % PALETTE.length];
    }

    function drawDetections() {
      if (!loadedImage) return;

      // Fit canvas cleanly within container width while preserving aspect ratio
      const maxWidth = Math.min(880, dropzone.clientWidth || 880);
      const scale = maxWidth / loadedImage.naturalWidth;
      canvas.width = Math.round(loadedImage.naturalWidth * scale);
      canvas.height = Math.round(loadedImage.naturalHeight * scale);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(loadedImage, 0, 0, canvas.width, canvas.height);

      const origW = (latestImageSize && latestImageSize.width) || loadedImage.naturalWidth;
      const origH = (latestImageSize && latestImageSize.height) || loadedImage.naturalHeight;
      const scaleX = canvas.width / origW;
      const scaleY = canvas.height / origH;

      latestDetections.forEach((det) => {
        const label = det.class || "object";
        const pct = ((det.confidence || 0) * 100).toFixed(1) + "%";
        const text = `${label} (${pct})`;
        const color = colorForClass(label, det.class_id);

        let left, top, boxW, boxH;
        if (typeof det.x === "number" && typeof det.y === "number" && typeof det.width === "number" && typeof det.height === "number") {
          left = (det.x - det.width / 2) * scaleX;
          top = (det.y - det.height / 2) * scaleY;
          boxW = det.width * scaleX;
          boxH = det.height * scaleY;
        } else if (typeof det.x_min === "number") {
          left = det.x_min * scaleX;
          top = det.y_min * scaleY;
          boxW = (det.x_max - det.x_min) * scaleX;
          boxH = (det.y_max - det.y_min) * scaleY;
        } else {
          return;
        }

        // Bounding box
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(left, top, boxW, boxH);

        // Label badge above box (or inside top edge if near top of image)
        ctx.font = "bold 12px Arial, sans-serif";
        const textMetrics = ctx.measureText(text);
        const padX = 6;
        const badgeW = textMetrics.width + padX * 2;
        const badgeH = 20;
        const badgeY = top >= badgeH + 2 ? top - badgeH - 2 : top + 2;

        ctx.fillStyle = color;
        ctx.fillRect(left, badgeY, badgeW, badgeH);

        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, left + padX, badgeY + 14);
      });
    }

    function setFile(file) {
      if (!file || !file.type.startsWith("image/")) {
        alert("Please select a valid image file.");
        return;
      }
      selectedFile = file;
      latestDetections = [];
      latestImageSize = null;
      dropText.textContent = `Selected: ${file.name}`;
      runBtn.disabled = false;

      const reader = new FileReader();
      reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
          loadedImage = img;
          canvasWrap.style.display = "block";
          drawDetections();
        };
        img.src = e.target.result;
      };
      reader.readAsDataURL(file);
    }

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length > 0) {
        setFile(e.dataTransfer.files[0]);
      }
    });

    runBtn.addEventListener("click", async () => {
      if (!selectedFile) return;
      runBtn.disabled = true;
      output.textContent = "Running inference...";

      const formData = new FormData();
      formData.append("file", selectedFile);

      const conf = encodeURIComponent(confInput.value || "0.35");
      const useCache = encodeURIComponent(cacheInput.checked);

      try {
        const res = await fetch(`/run-workflow?min_confidence=${conf}&use_cache=${useCache}`, {
          method: "POST",
          body: formData,
        });
        const data = await res.json();
        latestDetections = data.detections || [];
        latestImageSize = data.image_size || null;
        drawDetections();
        output.textContent = JSON.stringify({
          total_detections: data.total_detections,
          class_counts: data.class_counts,
          detections: data.detections
        }, null, 2);
      } catch (err) {
        output.textContent = "Error: " + err.message;
      } finally {
        runBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "workspace_name": WORKSPACE_NAME,
        "workflow_id": WORKFLOW_ID,
        "image_input_key": IMAGE_INPUT_KEY,
    }


@app.post("/run-workflow")
async def run_retail_workflow(
    file: UploadFile = File(...),
    workflow_id: Optional[str] = Query(default=None),
    use_cache: bool = Query(default=True),
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        raw_bytes = await file.read()
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    active_workflow_id = workflow_id or WORKFLOW_ID

    try:
        result = client.run_workflow(
            workspace_name=WORKSPACE_NAME,
            workflow_id=active_workflow_id,
            images={
                IMAGE_INPUT_KEY: pil_image,
            },
            use_cache=use_cache,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Roboflow workflow execution failed: {exc}") from exc

    detections = extract_detections(result, min_confidence=min_confidence)
    class_counts: dict[str, int] = {}
    for det in detections:
        label = str(det.get("class", "unknown"))
        class_counts[label] = class_counts.get(label, 0) + 1

    return {
        "workspace_name": WORKSPACE_NAME,
        "workflow_id": active_workflow_id,
        "image_size": {"width": pil_image.width, "height": pil_image.height},
        "total_detections": len(detections),
        "class_counts": class_counts,
        "detections": detections,
        "result": result,
    }