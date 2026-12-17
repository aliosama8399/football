"""
FastAPI Routes for Tactical Camera Match Summary & Team Network Analysis.

Provides:
  - POST /api/v1/vision/upload            -> Upload match summary / tactical cam video
  - POST /api/v1/vision/analyze           -> Launch async 7-stage CV + Network + SLM analysis
  - GET  /api/v1/vision/jobs              -> List recent tactical vision jobs
  - GET  /api/v1/vision/jobs/{job_id}     -> Poll progress & retrieve full TacticalMatchAnalysisResult
  - GET  /api/v1/vision/jobs/{job_id}/video -> Stream annotated H.264 MP4 with HTTP Range support
  - POST /api/v1/vision/compare-detectors -> Compare Football Pretrained YOLO vs MS COCO
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse

from api.dependencies import get_vision_api_service
from api.services.vision_service import VisionApiService
from vision.schemas import (
    AnalyzeVideoRequest,
    DetectorCompareRequest,
    DetectorCompareResponse,
    VideoUploadResponse,
    VisionJobStatusResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/vision", tags=["Tactical Camera Vision"])


@router.post("/upload", response_model=VideoUploadResponse)
async def upload_tactical_video(
    file: UploadFile = File(...),
    service: VisionApiService = Depends(get_vision_api_service),
):
    """Upload a match summary or tactical camera video (.mp4/.mkv/.avi/.mov/.webm)."""
    try:
        return service.save_uploaded_video(file.filename or "match.mp4", file.file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Video upload failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Video upload failed: {exc}") from exc


@router.post("/analyze", response_model=VisionJobStatusResponse)
async def start_tactical_analysis(
    payload: AnalyzeVideoRequest,
    request: Request,
    service: VisionApiService = Depends(get_vision_api_service),
):
    """Trigger the async 7-stage CV + Network + Shape + SLM tactical analysis job."""
    try:
        rag_sys = getattr(request.app.state, "rag_system", None)
        return service.start_analysis_job(payload, rag_system=rag_sys)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Failed launching tactical vision job: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed starting analysis: {exc}") from exc


@router.get("/jobs", response_model=Dict[str, Any])
async def list_tactical_jobs(
    limit: int = 20,
    service: VisionApiService = Depends(get_vision_api_service),
):
    """List recent tactical vision jobs."""
    return {"jobs": service.list_jobs(limit=max(1, min(100, limit)))}


@router.get("/jobs/{job_id}", response_model=VisionJobStatusResponse)
async def get_tactical_job(
    job_id: str,
    service: VisionApiService = Depends(get_vision_api_service),
):
    """Poll job progress, logs, and completed TacticalMatchAnalysisResult."""
    try:
        return service.get_job_status(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel", response_model=VisionJobStatusResponse)
async def cancel_tactical_job(
    job_id: str,
    service: VisionApiService = Depends(get_vision_api_service),
):
    """Cooperatively cancel an active tactical vision job."""
    try:
        return service.cancel_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/video")
async def stream_annotated_video(
    job_id: str,
    request: Request,
    service: VisionApiService = Depends(get_vision_api_service),
):
    """Stream annotated H.264 MP4 with HTTP Range (206 Partial Content) support for browser seeking."""
    try:
        video_path: Path = service.get_annotated_video_path(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    file_size = video_path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        def _iter_full():
            with open(video_path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 256)
                    if not chunk:
                        break
                    yield chunk

        return StreamingResponse(
            _iter_full(),
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
            },
        )

    try:
        unit, byte_range = range_header.strip().split("=", 1)
        if unit != "bytes":
            raise ValueError("Only bytes range supported")
        start_s, end_s = byte_range.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)
        if start < 0 or start > end or start >= file_size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
    except Exception:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    content_len = end - start + 1

    def _iter_range():
        with open(video_path, "rb") as f:
            f.seek(start)
            remaining = content_len
            while remaining > 0:
                chunk = f.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(
        _iter_range(),
        status_code=206,
        media_type="video/mp4",
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_len),
        },
    )


@router.post("/compare-detectors", response_model=DetectorCompareResponse)
async def compare_detectors(
    payload: DetectorCompareRequest,
    service: VisionApiService = Depends(get_vision_api_service),
):
    """Compare Football-Pretrained YOLO checkpoints vs MS COCO baseline on the uploaded video."""
    try:
        return service.compare_detectors(
            video_id=payload.video_id,
            sample_frames=payload.sample_frames,
            include_nafie=payload.include_nafie,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Detector comparison failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}") from exc
