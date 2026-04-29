import os
import io
import uuid
import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

from inference import XRayAnalyzer
from report_generator import generate_pdf_report

app = FastAPI(title="Nexus AI X-Ray API", version="2.0")

# ── CORS — allow React dev server ────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load models once at boot ─────────────────────────────────────────────────
analyzer: XRayAnalyzer = None

@app.on_event("startup")
async def startup_event():
    global analyzer
    analyzer = XRayAnalyzer()

# ── Output directory ─────────────────────────────────────────────────────────
BASE_DIR    = r"e:\Projects\DL\X-RAY"
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── API — Analyze X-Ray ───────────────────────────────────────────────────────
@app.post("/api/analyze")
async def analyze_xray(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        image_bytes = await file.read()
        image       = Image.open(io.BytesIO(image_bytes))

        # Stage 1 + 2: vision + text inference
        result = analyzer.analyze(image)

        # Stage 3 (Phase 6): professional PDF report
        report_id  = str(uuid.uuid4())[:8].upper()
        pdf_path   = os.path.join(REPORTS_DIR, f"NEXUS_{report_id}.pdf")
        generate_pdf_report(result, pdf_path, original_image=image.copy())

        result["report_id"] = f"NEXUS_{report_id}.pdf"
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── API — Download PDF ────────────────────────────────────────────────────────
@app.get("/api/download/{report_id}")
async def download_report(report_id: str):
    # Guard against path traversal
    safe_name = os.path.basename(report_id)
    pdf_path  = os.path.join(REPORTS_DIR, safe_name)

    if os.path.exists(pdf_path):
        return FileResponse(
            pdf_path,
            filename=safe_name,
            media_type="application/pdf"
        )
    raise HTTPException(status_code=404, detail="Report not found. Please re-analyze.")


# ── API — Health check ────────────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "models_loaded": analyzer is not None,
        "timestamp": datetime.datetime.now().isoformat()
    }
