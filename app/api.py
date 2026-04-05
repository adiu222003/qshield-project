"""
Q-Shield — FastAPI Backend

Endpoints:
    POST /scan          Upload QR image for full pipeline analysis
    GET  /status        Health-check
    POST /report        Report false positive / negative
    GET  /scan_history  Retrieve past scan results (SQLite-backed)
"""

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from qshield.config import SCAN_DB_PATH
from qshield.pipeline import run_pipeline
from qshield.utils import get_logger

logger = get_logger("api")

app = FastAPI(
    title="Q-Shield",
    description="Hybrid QR-code phishing (quishing) detection API",
    version="1.0.0",
)

# Allow Streamlit / browser CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── SQLite setup ─────────────────────────────────────────────

def _init_db() -> None:
    """Create the scan_history table if it doesn't exist."""
    SCAN_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(SCAN_DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            url_raw     TEXT,
            url_final   TEXT,
            total_score INTEGER,
            classification TEXT,
            result_json TEXT
        )
    """)
    conn.commit()
    conn.close()


def _save_scan(result: dict) -> None:
    """Persist a scan result to the SQLite database."""
    try:
        conn = sqlite3.connect(str(SCAN_DB_PATH))
        conn.execute(
            """INSERT INTO scan_history
               (timestamp, url_raw, url_final, total_score, classification, result_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                datetime.utcnow().isoformat(),
                result.get("url_raw"),
                result.get("url_final"),
                result.get("total_score", 0),
                result.get("classification", "SAFE"),
                json.dumps(result, default=str),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        logger.warning("Failed to save scan history: %s", exc)


_init_db()


# ── Endpoints ────────────────────────────────────────────────

@app.get("/status")
async def status():
    """Health check."""
    return {"status": "ok", "service": "Q-Shield", "version": "1.0.0"}


@app.post("/scan")
async def scan(file: UploadFile = File(...)):
    """
    Upload a QR code image and receive a full phishing analysis.
    """
    print("HI")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    if len(image_bytes) > 10_000_000:  # 10 MB limit
        raise HTTPException(status_code=400, detail="File too large (max 10 MB)")

    start = time.time()

    try:
        print("Run pipeline")
        result = run_pipeline(image_bytes)
    except Exception as exc:
        logger.exception("Pipeline error")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}")

    result["latency_ms"] = round((time.time() - start) * 1000)

    # Persist to history
    _save_scan(result)
    print("Return result")
    return JSONResponse(content=result)


@app.post("/report")
async def report_feedback(
    url: str,
    is_false_positive: bool = False,
    is_false_negative: bool = False,
    comment: Optional[str] = None,
):
    """
    Submit feedback for a scanned URL (false positive / negative).
    """
    # In production this would write to a review queue / database
    logger.info(
        "Feedback received: url=%s, FP=%s, FN=%s, comment=%s",
        url, is_false_positive, is_false_negative, comment,
    )
    return {
        "status": "received",
        "url": url,
        "is_false_positive": is_false_positive,
        "is_false_negative": is_false_negative,
    }


@app.get("/scan_history")
async def scan_history(limit: int = Query(20, ge=1, le=100)):
    """
    Retrieve past scan results (most recent first).
    """
    try:
        conn = sqlite3.connect(str(SCAN_DB_PATH))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, timestamp, url_raw, url_final, total_score, classification "
            "FROM scan_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as exc:
        logger.warning("Failed to read scan history: %s", exc)
        return []
