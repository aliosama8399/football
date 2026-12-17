"""
VisionApiService — Backend Application Use-Case Service for Tactical Camera Vision.

Matches `Best11ApiService` and `ScoutApiService`:
  - `api/routes/vision.py` & `api/graphql/resolvers.py` -> HTTP/GraphQL layer
  - `api/services/vision_service.py` (`VisionApiService`) -> Job lifecycle, cancellation, validation
  - `api/services/vision/service.py` (`TacticalVisionService`) -> Streaming CV + Network + SLM facade
  - `api/repositories/vision_repo.py` (`VisionRepository`) -> Video uploads, trajectories, ledger
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from api.repositories.vision_repo import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_UPLOADS_DIR,
    VisionRepository,
)
from api.services.vision.service import RunningJobContext, TacticalVisionService
from vision.schemas import (
    AnalyzeVideoRequest,
    DetectorCompareResponse,
    TacticalMatchAnalysisResult,
    VideoUploadResponse,
    VisionJobStatusResponse,
)

# Backwards-compatible module attributes checked by tests / monkeypatches
UPLOADS_DIR = DEFAULT_UPLOADS_DIR
OUTPUTS_DIR = DEFAULT_OUTPUTS_DIR
LEDGER_PATH = DEFAULT_LEDGER_PATH
FootballDetectorTracker: Any = None

logger = logging.getLogger(__name__)


@dataclass
class _VisionJobState:
    job_id: str
    video_id: str
    status: str  # PENDING | RUNNING | SUCCESS | FAILED | CANCELLED
    stage_index: int
    stage_name: str
    progress_pct: int
    processed_frames: int
    total_frames: int
    started_at: str
    ended_at: Optional[str] = None
    duration_s: float = 0.0
    current_window: int = 0
    total_windows: int = 1
    fps_throughput: float = 0.0
    eta_seconds: Optional[int] = None
    error: Optional[str] = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=250))
    result: Optional[TacticalMatchAnalysisResult] = None
    video_output_path: Optional[Path] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


class VisionApiService:
    """Thread-safe application service managing vision jobs, uploads, and cancellation."""

    def __init__(
        self,
        repository: Optional[VisionRepository] = None,
        domain_service: Optional[TacticalVisionService] = None,
    ) -> None:
        self.repository = repository or VisionRepository()
        self.domain = domain_service or TacticalVisionService(self.repository)
        self._lock = threading.Lock()
        self._jobs: Dict[str, _VisionJobState] = {}

    def save_uploaded_video(self, filename: str, file_obj: Any) -> VideoUploadResponse:
        return self.repository.save_uploaded_video(filename, file_obj)

    def resolve_video_path(self, video_id: str) -> Path:
        return self.repository.resolve_video_path(video_id)

    def compare_detectors(
        self,
        video_id: str,
        sample_frames: int = 20,
        include_nafie: bool = True,
    ) -> DetectorCompareResponse:
        from vision.pipeline.detector_tracker import benchmark_detectors_on_video

        video_path = self.repository.resolve_video_path(video_id)
        evaluated, benchmarks, winner_key, summary = benchmark_detectors_on_video(
            str(video_path),
            sample_frames=sample_frames,
            include_nafie=include_nafie,
        )
        return DetectorCompareResponse(
            video_id=video_id,
            frames_sampled=evaluated,
            benchmarks=benchmarks,
            winner_key=winner_key,
            coco_comparison_summary=summary,
        )

    def start_analysis_job(self, req: AnalyzeVideoRequest, rag_system: Any = None) -> VisionJobStatusResponse:
        video_path = self.repository.resolve_video_path(req.video_id)
        job_id = f"vis_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        state = _VisionJobState(
            job_id=job_id,
            video_id=req.video_id,
            status="RUNNING",
            stage_index=1,
            stage_name="Initializing CV Pipeline",
            progress_pct=3,
            processed_frames=0,
            total_frames=0,
            started_at=datetime.now().isoformat(),
        )
        with self._lock:
            self._jobs[job_id] = state

        worker = threading.Thread(
            target=self._run_pipeline_worker,
            args=(state, video_path, req, rag_system),
            daemon=True,
            name=f"VisionWorker-{job_id}",
        )
        worker.start()
        return self.get_job_status(job_id)

    def cancel_job(self, job_id: str) -> VisionJobStatusResponse:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                raise FileNotFoundError(f"Vision job '{job_id}' not found.")
            if state.status in ("PENDING", "RUNNING"):
                state.cancel_event.set()
                state.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] Cancel signal received.")
        return self.get_job_status(job_id)

    def _log(self, state: _VisionJobState, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            state.logs.append(line)
        logger.info("[%s] %s", state.job_id, msg)

    def _set_stage(self, state: _VisionJobState, idx: int, name: str, pct: int) -> None:
        with self._lock:
            state.stage_index = idx
            state.stage_name = name
            state.progress_pct = pct

    def _update_progress(
        self,
        state: _VisionJobState,
        processed: int,
        total: int,
        cur_win: int,
        tot_win: int,
        fps: float,
        eta_s: Optional[int],
        pct: int,
    ) -> None:
        with self._lock:
            state.processed_frames = processed
            state.total_frames = total
            state.current_window = cur_win
            state.total_windows = tot_win
            state.fps_throughput = fps
            state.eta_seconds = eta_s
            state.progress_pct = pct

    @staticmethod
    def _record_metrics(status: str, detector: str, frames: int, fps: float) -> None:
        try:
            from monitoring.metrics_registry import record_vision_job_metrics

            record_vision_job_metrics(status=status, detector=detector, frames=frames, fps=fps)
        except Exception:
            pass

    def _run_pipeline_worker(
        self,
        state: _VisionJobState,
        video_path: Path,
        req: AnalyzeVideoRequest,
        rag_system: Any,
    ) -> None:
        t_start = time.perf_counter()

        def _set_vid(out_path: Path) -> None:
            with self._lock:
                state.video_output_path = out_path

        ctx = RunningJobContext(
            job_id=state.job_id,
            cancel_event=state.cancel_event,
            set_stage=lambda i, n, p: self._set_stage(state, i, n, p),
            log=lambda m: self._log(state, m),
            update_progress=lambda p, t, cw, tw, fps, eta, pct: self._update_progress(state, p, t, cw, tw, fps, eta, pct),
            set_video_output=_set_vid,
        )

        try:
            result = self.domain.run_pipeline(ctx, video_path, req, rag_system=rag_system)
            duration_s = round(time.perf_counter() - t_start, 2)

            if result is None:
                with self._lock:
                    state.status = "CANCELLED"
                    state.stage_name = "Job Cancelled by User"
                    state.ended_at = datetime.now().isoformat()
                    state.duration_s = duration_s
                self._log(state, f"Job cancelled cleanly after {duration_s}s.")
                self.repository.persist_job_state(
                    state.job_id, state.video_id, "CANCELLED", state.started_at, state.ended_at, duration_s, None, None
                )
                self._record_metrics("CANCELLED", req.detector_model, state.processed_frames, state.fps_throughput)
                return

            with self._lock:
                state.result = result
                state.status = "SUCCESS"
                state.stage_index = 7
                state.stage_name = "Match Tactical Analysis & SLM Report Complete"
                state.progress_pct = 100
                state.ended_at = datetime.now().isoformat()
                state.duration_s = duration_s

            self.repository.persist_job_state(
                state.job_id, state.video_id, "SUCCESS", state.started_at, state.ended_at, duration_s, None, result
            )
            self._record_metrics(
                "SUCCESS",
                result.scene_summary.detector_used,
                result.scene_summary.sampled_frames,
                state.fps_throughput,
            )
            self._log(state, f"Job completed successfully in {duration_s}s.")

        except Exception as exc:
            logger.error("Vision pipeline job %s failed: %s", state.job_id, exc, exc_info=True)
            duration_s = round(time.perf_counter() - t_start, 2)
            with self._lock:
                state.status = "FAILED"
                state.error = str(exc)
                state.ended_at = datetime.now().isoformat()
                state.duration_s = duration_s
            self._log(state, f"FAILED: {exc}")
            self.repository.persist_job_state(
                state.job_id, state.video_id, "FAILED", state.started_at, state.ended_at, duration_s, str(exc), None
            )
            self._record_metrics("FAILED", req.detector_model, state.processed_frames, state.fps_throughput)

    def get_job_status(self, job_id: str) -> VisionJobStatusResponse:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is not None:
                return VisionJobStatusResponse(
                    job_id=state.job_id,
                    video_id=state.video_id,
                    status=state.status,
                    stage_index=state.stage_index,
                    stage_name=state.stage_name,
                    progress_pct=state.progress_pct,
                    processed_frames=state.processed_frames,
                    total_frames=state.total_frames,
                    current_window=state.current_window,
                    total_windows=state.total_windows,
                    fps_throughput=state.fps_throughput,
                    eta_seconds=state.eta_seconds,
                    started_at=state.started_at,
                    ended_at=state.ended_at,
                    duration_s=state.duration_s,
                    error=state.error,
                    logs=list(state.logs),
                    result=state.result,
                )

        res = self.repository.load_result(job_id)
        if res is not None:
            return VisionJobStatusResponse(
                job_id=res.job_id,
                video_id=res.video_id,
                status="SUCCESS",
                stage_index=7,
                stage_name="Completed (Loaded from disk)",
                progress_pct=100,
                processed_frames=res.scene_summary.sampled_frames,
                total_frames=res.scene_summary.sampled_frames,
                current_window=res.scene_summary.windows_processed,
                total_windows=res.scene_summary.windows_processed,
                started_at=res.created_at,
                ended_at=res.created_at,
                result=res,
            )
        raise FileNotFoundError(f"Vision job '{job_id}' not found.")

    def get_annotated_video_path(self, job_id: str) -> Path:
        with self._lock:
            state = self._jobs.get(job_id)
            in_mem = state.video_output_path if state else None
        return self.repository.get_annotated_video_path(job_id, in_mem_path=in_mem)

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            in_mem = {
                jid: {
                    "job_id": st.job_id,
                    "video_id": st.video_id,
                    "status": st.status,
                    "progress_pct": st.progress_pct,
                    "stage_name": st.stage_name,
                    "started_at": st.started_at,
                    "duration_s": st.duration_s,
                }
                for jid, st in self._jobs.items()
            }
        for row in self.repository.read_ledger(limit=limit * 2):
            jid = row.get("job_id")
            if jid and jid not in in_mem:
                in_mem[jid] = row
        ordered = sorted(in_mem.values(), key=lambda x: str(x.get("started_at", "")), reverse=True)
        return ordered[:limit]


# Singleton & backwards-compatible alias
vision_job_manager = VisionApiService()
VisionJobManager = VisionApiService
