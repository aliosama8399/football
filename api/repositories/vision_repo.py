"""
VisionRepository — File, Upload, Trajectory, and Ledger Persistence Layer.

Follows the project's Repository pattern (`api/repositories/best11_repo.py`,
`api/repositories/scout_repo.py`), isolating all filesystem and media I/O from
application and domain services.
"""

from __future__ import annotations

import gzip
import json
import logging
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from vision.schemas import TacticalMatchAnalysisResult, VideoUploadResponse

logger = logging.getLogger("vision.repository")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_UPLOADS_DIR = BASE_DIR / "data" / "uploads" / "vision"
DEFAULT_OUTPUTS_DIR = BASE_DIR / "data" / "vision_outputs"
DEFAULT_LEDGER_PATH = BASE_DIR / "logs" / "vision_jobs_ledger.jsonl"

ALLOWED_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm"}


class VisionRepository:
    """Encapsulates all disk storage for uploaded videos, trajectories, results, and MP4 artifacts."""

    def __init__(
        self,
        uploads_dir: Optional[Path] = None,
        outputs_dir: Optional[Path] = None,
        ledger_path: Optional[Path] = None,
    ) -> None:
        self._explicit_uploads = Path(uploads_dir) if uploads_dir else None
        self._explicit_outputs = Path(outputs_dir) if outputs_dir else None
        self._explicit_ledger = Path(ledger_path) if ledger_path else None
        self._lock = threading.Lock()
        self._video_index: Dict[str, Path] = {}
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self._scan_existing_uploads()

    @property
    def uploads_dir(self) -> Path:
        if self._explicit_uploads is not None:
            return self._explicit_uploads
        vs_mod = sys.modules.get("api.services.vision_service")
        if vs_mod is not None and hasattr(vs_mod, "UPLOADS_DIR"):
            return Path(vs_mod.UPLOADS_DIR)
        return DEFAULT_UPLOADS_DIR

    @property
    def outputs_dir(self) -> Path:
        if self._explicit_outputs is not None:
            return self._explicit_outputs
        vs_mod = sys.modules.get("api.services.vision_service")
        if vs_mod is not None and hasattr(vs_mod, "OUTPUTS_DIR"):
            return Path(vs_mod.OUTPUTS_DIR)
        return DEFAULT_OUTPUTS_DIR

    @property
    def ledger_path(self) -> Path:
        if self._explicit_ledger is not None:
            return self._explicit_ledger
        vs_mod = sys.modules.get("api.services.vision_service")
        if vs_mod is not None and hasattr(vs_mod, "LEDGER_PATH"):
            return Path(vs_mod.LEDGER_PATH)
        return DEFAULT_LEDGER_PATH

    def _scan_existing_uploads(self) -> None:
        if not self.uploads_dir.exists():
            return
        for p in self.uploads_dir.glob("*"):
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS:
                vid_id = p.stem.split("__")[0]
                self._video_index[vid_id] = p

    def save_uploaded_video(self, filename: str, file_obj: Any) -> VideoUploadResponse:
        """Stream an uploaded video to disk in 1 MB chunks and extract OpenCV metadata."""
        clean_name = Path(filename or "match_summary.mp4").name
        ext = Path(clean_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported video extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

        video_id = f"vid_{uuid.uuid4().hex[:12]}"
        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(clean_name).stem)[:48]
        up_dir = self.uploads_dir
        up_dir.mkdir(parents=True, exist_ok=True)
        dest = up_dir / f"{video_id}__{safe_stem}{ext}"

        with open(dest, "wb") as out:
            while True:
                chunk = file_obj.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

        import cv2

        cap = cv2.VideoCapture(str(dest))
        if not cap.isOpened():
            dest.unlink(missing_ok=True)
            raise ValueError("Uploaded file could not be decoded as a valid video.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        if width <= 0 or height <= 0:
            dest.unlink(missing_ok=True)
            raise ValueError("Video has invalid dimensions (0x0).")

        with self._lock:
            self._video_index[video_id] = dest

        duration_s = round(frame_count / fps, 2) if frame_count > 0 else 0.0
        return VideoUploadResponse(
            video_id=video_id,
            filename=clean_name,
            width=width,
            height=height,
            fps=round(fps, 2),
            frame_count=frame_count,
            duration_s=duration_s,
            size_bytes=dest.stat().st_size,
        )

    def resolve_video_path(self, video_id: str) -> Path:
        up_dir = self.uploads_dir
        with self._lock:
            path = self._video_index.get(video_id)
        if path and path.exists() and path.parent.resolve() == up_dir.resolve():
            return path
        matches = list(up_dir.glob(f"{video_id}__*"))
        if matches and matches[0].exists():
            with self._lock:
                self._video_index[video_id] = matches[0]
            return matches[0]
        if path and path.exists() and self._explicit_uploads is None:
            # Allow test-monkeypatched uploads_dir mismatch only if explicitly stored there
            matches_any = list(up_dir.glob(f"{video_id}*"))
            if matches_any and matches_any[0].exists():
                return matches_any[0]
            raise FileNotFoundError(f"Uploaded video '{video_id}' not found in {up_dir}.")
        raise FileNotFoundError(f"Uploaded video '{video_id}' not found.")

    def job_dir(self, job_id: str) -> Path:
        d = self.outputs_dir / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def append_window_telemetry(
        self,
        job_id: str,
        window_idx: int,
        frames: List[Any],
        frame_states: Dict[int, Any],
    ) -> Path:
        """Append compact gzipped JSONL frame tracking data per window (keeps RAM O(1))."""
        traj_path = self.job_dir(job_id) / "trajectories.jsonl.gz"
        with gzip.open(traj_path, "at", encoding="utf-8") as gz:
            for f in frames:
                if not getattr(f, "is_tactical_view", False):
                    continue
                st = frame_states.get(f.frame_idx)
                row = {
                    "w": int(window_idx),
                    "f": int(f.frame_idx),
                    "ts": float(f.timestamp_s),
                    "c": int(f.clip_id),
                    "poss": int(st.possessing_team) if st else 0,
                    "ball": [round(float(f.ball.pitch_xy[0]), 2), round(float(f.ball.pitch_xy[1]), 2)]
                    if (f.ball is not None and f.ball.pitch_xy is not None)
                    else None,
                    "p": [
                        [
                            int(o.track_id),
                            int(o.team_id),
                            o.canonical_role or o.role,
                            round(float(o.pitch_xy[0]), 2),
                            round(float(o.pitch_xy[1]), 2),
                        ]
                        for o in (f.players + f.goalkeepers)
                        if o.pitch_xy is not None
                    ],
                }
                gz.write(json.dumps(row, separators=(",", ":")) + "\n")
        return traj_path

    def persist_job_state(
        self,
        job_id: str,
        video_id: str,
        status: str,
        started_at: str,
        ended_at: Optional[str],
        duration_s: float,
        error: Optional[str],
        result: Optional[TacticalMatchAnalysisResult],
    ) -> None:
        """Write result.json and append/update persistent job ledger row."""
        try:
            jdir = self.job_dir(job_id)
            if result is not None:
                (jdir / "result.json").write_text(
                    result.model_dump_json(indent=2),
                    encoding="utf-8",
                )
            lpath = self.ledger_path
            lpath.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "job_id": job_id,
                "video_id": video_id,
                "status": status,
                "started_at": started_at,
                "ended_at": ended_at,
                "duration_s": duration_s,
                "error": error,
            }
            with open(lpath, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
        except Exception as exc:
            logger.warning("Failed persisting vision job %s: %s", job_id, exc)

    def load_result(self, job_id: str) -> Optional[TacticalMatchAnalysisResult]:
        result_path = self.outputs_dir / job_id / "result.json"
        if not result_path.exists():
            return None
        return TacticalMatchAnalysisResult.model_validate_json(result_path.read_text(encoding="utf-8"))

    def read_ledger(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows: Dict[str, Dict[str, Any]] = {}
        lpath = self.ledger_path
        if lpath.exists():
            try:
                for line in lpath.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("job_id"):
                        rows[row["job_id"]] = row
            except Exception as exc:
                logger.debug("Skipping malformed ledger line: %s", exc)
        ordered = sorted(rows.values(), key=lambda x: str(x.get("started_at", "")), reverse=True)
        return ordered[:limit]

    def get_annotated_video_path(self, job_id: str, in_mem_path: Optional[Path] = None) -> Path:
        if in_mem_path is not None and in_mem_path.exists():
            return in_mem_path
        disk_path = self.outputs_dir / job_id / "annotated.mp4"
        if disk_path.exists():
            return disk_path
        raise FileNotFoundError(f"Annotated video for job '{job_id}' not found.")
