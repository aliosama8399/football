"""
Tactical Video Annotator & Browser-Compatible H.264 MP4 Encoder.

Draws:
  - Perspective-projected live team network passing lanes & defensive chain links
  - Red exposed-gap alerts (> 16m) between out-of-position defenders
  - Team-colored ground foot ellipses + role tags + active ball-carrier halo
  - 2D metric radar minimap (105m x 68m) with live convex hulls & player dots
  - Top HUD banner (Possession %, Pass Counts, Active Formation & Block)

Encodes directly to H.264 yuv420p MP4 (+faststart) using imageio-ffmpeg so
Chrome/Edge/Firefox <video> tags play immediately without codec errors.
"""

from __future__ import annotations

import logging
import subprocess
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from vision.analytics.possession_passes import FramePossessionState
from vision.analytics.team_network import FrameNetworkOverlay
from vision.pipeline.detector_tracker import FrameDetections
from vision.pipeline.homography import PitchHomographyMapper

logger = logging.getLogger(__name__)

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


def _ensure_vibrant_bgr(rgb: List[int], fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Convert kit RGB to high-contrast BGR, boosting dark kits and avoiding grass-green / purple hues."""
    if len(rgb) != 3:
        return fallback
    bgr = np.uint8([[[int(rgb[2]), int(rgb[1]), int(rgb[0])]]])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int32)
    h_val, s_val, v_val = int(hsv[0, 0, 0]), int(hsv[0, 0, 1]), int(hsv[0, 0, 2])

    # Avoid purple/violet/indigo hues (HSV H in 125..162) -> map to crimson or azure
    if 125 <= h_val <= 162 and s_val >= 35:
        h_val = 172 if h_val >= 144 else 102

    # Avoid blending into green turf (HSV H in 34..84)
    if 34 <= h_val <= 84 and s_val >= 40:
        return fallback

    if v_val < 190:
        v_val = 215
    if s_val >= 28 and s_val < 95:
        s_val = 110

    hsv[0, 0, 0] = max(0, min(179, h_val))
    hsv[0, 0, 1] = max(0, min(255, s_val))
    hsv[0, 0, 2] = max(0, min(255, v_val))
    out_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    return (int(out_bgr[0]), int(out_bgr[1]), int(out_bgr[2]))


class _H264PipeWriter:
    """Streams BGR frames to an H.264 MP4 file via imageio-ffmpeg, with mp4v fallback."""

    def __init__(self, out_path: Path, width: int, height: int, fps: float) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        # H.264 requires even dimensions
        self.width = width if width % 2 == 0 else width - 1
        self.height = height if height % 2 == 0 else height - 1
        self.fps = max(1.0, float(fps))
        self._proc: Optional[subprocess.Popen] = None
        self._cv_writer: Optional[cv2.VideoWriter] = None

        try:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.2f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.out_path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            logger.warning("imageio-ffmpeg pipe unavailable (%s); falling back to cv2 mp4v.", exc)
            self._cv_writer = cv2.VideoWriter(
                str(self.out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(frame_bgr.tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                    self._proc.stdin = None
                err = self._proc.stderr.read() if self._proc.stderr else b""
                self._proc.wait(timeout=60)
                if self._proc.returncode != 0:
                    logger.warning("ffmpeg exited %s: %s", self._proc.returncode, err.decode(errors="ignore")[-400:])
            except Exception as exc:
                logger.warning("ffmpeg close warning: %s", exc)
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


class TacticalVideoAnnotator:
    """Renders annotated match summary video with live networks and 2D tactical radar."""

    def __init__(
        self,
        team_a_name: str,
        team_b_name: str,
        team_a_rgb: List[int],
        team_b_rgb: List[int],
        possession_pct_a: float,
        possession_pct_b: float,
        passes_a: int,
        passes_b: int,
        atk_form_a: str,
        def_form_b: str,
    ) -> None:
        self.team_a_name = team_a_name
        self.team_b_name = team_b_name
        self.col_a = _ensure_vibrant_bgr(team_a_rgb, (102, 255, 0))
        self.col_b = _ensure_vibrant_bgr(team_b_rgb, (0, 175, 255))
        # Ensure Team A & B remain visually distinct on screen
        if float(np.linalg.norm(np.array(self.col_a) - np.array(self.col_b))) < 65.0:
            self.col_b = (0, 175, 255) if float(np.linalg.norm(np.array(self.col_a) - np.array([0, 175, 255]))) >= 65.0 else (255, 229, 0)
        self.poss_a = possession_pct_a
        self.poss_b = possession_pct_b
        self.passes_a = passes_a
        self.passes_b = passes_b
        self.atk_form_a = atk_form_a
        self.def_form_b = def_form_b
        self._ball_trail: Deque[Tuple[int, int]] = deque(maxlen=12)
        self._stream_writer: Optional[_H264PipeWriter] = None
        self._stream_w: int = 0
        self._stream_h: int = 0

    def update_hud_metrics(
        self,
        possession_pct_a: float,
        possession_pct_b: float,
        passes_a: int,
        passes_b: int,
        atk_form_a: str,
        def_form_b: str,
    ) -> None:
        """Update top HUD summary values dynamically between streaming windows."""
        self.poss_a = float(possession_pct_a)
        self.poss_b = float(possession_pct_b)
        self.passes_a = int(passes_a)
        self.passes_b = int(passes_b)
        if atk_form_a:
            self.atk_form_a = atk_form_a
        if def_form_b:
            self.def_form_b = def_form_b

    @staticmethod
    def _safe_img_pt(
        H_inv: Optional[np.ndarray],
        pitch_xy: Tuple[float, float],
        w: int,
        h: int,
    ) -> Optional[Tuple[int, int]]:
        if H_inv is None:
            return None
        res = PitchHomographyMapper.project_pitch_to_img(H_inv, pitch_xy)
        if res is None:
            return None
        u, v = res
        if -w <= u <= 2 * w and -h <= v <= 2 * h:
            return (u, v)
        return None

    def _draw_2d_radar(
        self,
        canvas: np.ndarray,
        det: FrameDetections,
        st: Optional[FramePossessionState],
        ov: Optional[FrameNetworkOverlay] = None,
    ) -> None:
        h, w = canvas.shape[:2]
        rw = max(210, min(280, int(w * 0.24)))
        rh = int(round(rw * (PITCH_WIDTH_M / PITCH_LENGTH_M)))
        x0 = w - rw - 16
        y0 = h - rh - 16
        if x0 < 10 or y0 < 60:
            return

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + rw, y0 + rh), (16, 26, 20), -1)
        cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x0 + rw, y0 + rh), (0, 255, 102), 1)

        def to_radar(px: float, py: float) -> Optional[Tuple[int, int]]:
            if not (np.isfinite(px) and np.isfinite(py)):
                return None
            rx = x0 + int(np.clip(px / PITCH_LENGTH_M, 0.0, 1.0) * rw)
            ry = y0 + int(np.clip(py / PITCH_WIDTH_M, 0.0, 1.0) * rh)
            return (rx, ry)

        # Pitch markings
        cv2.line(canvas, (x0 + rw // 2, y0), (x0 + rw // 2, y0 + rh), (70, 95, 80), 1)
        cv2.circle(canvas, (x0 + rw // 2, y0 + rh // 2), max(8, rh // 6), (70, 95, 80), 1)
        box_w = int(16.5 / PITCH_LENGTH_M * rw)
        box_top = y0 + int(13.84 / PITCH_WIDTH_M * rh)
        box_bot = y0 + int(54.16 / PITCH_WIDTH_M * rh)
        cv2.rectangle(canvas, (x0, box_top), (x0 + box_w, box_bot), (70, 95, 80), 1)
        cv2.rectangle(canvas, (x0 + rw - box_w, box_top), (x0 + rw, box_bot), (70, 95, 80), 1)

        # Live tactical network edges inside radar minimap
        if ov is not None:
            poss_team = st.possessing_team if st else 1
            atk_col = self.col_a if poss_team != 2 else self.col_b
            def_col = self.col_b if poss_team != 2 else self.col_a
            for a_m, b_m in ov.attacking_lanes:
                pa = to_radar(a_m[0], a_m[1])
                pb = to_radar(b_m[0], b_m[1])
                if pa and pb:
                    cv2.line(canvas, pa, pb, atk_col, 1, cv2.LINE_AA)
            for a_m, b_m in ov.defensive_links:
                pa = to_radar(a_m[0], a_m[1])
                pb = to_radar(b_m[0], b_m[1])
                if pa and pb:
                    cv2.line(canvas, pa, pb, def_col, 1, cv2.LINE_AA)
            for a_m, b_m in ov.carrier_lanes:
                pa = to_radar(a_m[0], a_m[1])
                pb = to_radar(b_m[0], b_m[1])
                if pa and pb:
                    cv2.line(canvas, pa, pb, (255, 229, 0), 1, cv2.LINE_AA)

        # Convex hulls per team
        for tid, col in ((1, self.col_a), (2, self.col_b)):
            pts = []
            for p in det.players:
                if p.team_id == tid and p.pitch_xy is not None:
                    rp = to_radar(p.pitch_xy[0], p.pitch_xy[1])
                    if rp is not None:
                        pts.append(rp)
            if len(pts) >= 3:
                arr = np.asarray(pts, dtype=np.int32)
                try:
                    hull = ConvexHull(arr)
                    hull_poly = arr[hull.vertices]
                    cv2.polylines(canvas, [hull_poly], True, col, 1, cv2.LINE_AA)
                except Exception:
                    pass
            for rx, ry in pts:
                cv2.circle(canvas, (rx, ry), 4, col, -1, cv2.LINE_AA)

        if st and st.ball_xy is not None:
            bp = to_radar(st.ball_xy[0], st.ball_xy[1])
            if bp is not None:
                cv2.circle(canvas, bp, 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, bp, 5, (0, 210, 255), 1, cv2.LINE_AA)

    def _draw_hud_banner(
        self,
        canvas: np.ndarray,
        det: FrameDetections,
        st: Optional[FramePossessionState],
    ) -> None:
        h, w = canvas.shape[:2]
        bar_h = 44
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (10, 12, 16), -1)
        cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
        cv2.line(canvas, (0, bar_h), (w, bar_h), (0, 255, 102), 1)

        poss_team = st.possessing_team if st else 0
        poss_label = (
            f"POSS: {self.team_a_name}"
            if poss_team == 1
            else (f"POSS: {self.team_b_name}" if poss_team == 2 else "CONTESTED")
        )
        total_sec = max(0, int(round(float(det.timestamp_s))))
        mm, ss = divmod(total_sec, 60)
        left_txt = f"{self.team_a_name} {self.poss_a:.0f}% ({self.passes_a}P) vs {self.team_b_name} {self.poss_b:.0f}% ({self.passes_b}P)"
        right_txt = f"{mm:02d}:{ss:02d} | {poss_label} | CLIP #{det.clip_id} | SHAPE {self.atk_form_a} / {self.def_form_b}"

        cv2.putText(canvas, left_txt, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 240, 245), 1, cv2.LINE_AA)
        text_sz = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        rx = max(14, w - text_sz[0] - 14)
        if rx > 400:
            cv2.putText(canvas, right_txt, (rx, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 102), 1, cv2.LINE_AA)

    def _compose_annotated_frame(
        self,
        frame: np.ndarray,
        det: FrameDetections,
        st: Optional[FramePossessionState],
        ov: Optional[FrameNetworkOverlay],
        w: int,
        h: int,
    ) -> np.ndarray:
        """Draw tactical pitch network, players, ball trail, radar minimap, and HUD onto one frame."""
        canvas = frame.copy()

        if det.is_tactical_view and ov is not None and det.H_pitch_to_img is not None:
            net_layer = canvas.copy()
            for a_m, b_m in ov.attacking_lanes:
                pa = self._safe_img_pt(det.H_pitch_to_img, a_m, w, h)
                pb = self._safe_img_pt(det.H_pitch_to_img, b_m, w, h)
                if pa and pb:
                    cv2.line(net_layer, pa, pb, (102, 255, 0), 2, cv2.LINE_AA)
            for a_m, b_m in ov.defensive_links:
                pa = self._safe_img_pt(det.H_pitch_to_img, a_m, w, h)
                pb = self._safe_img_pt(det.H_pitch_to_img, b_m, w, h)
                if pa and pb:
                    cv2.line(net_layer, pa, pb, (0, 175, 255), 2, cv2.LINE_AA)
            cv2.addWeighted(net_layer, 0.68, canvas, 0.32, 0, canvas)

            for a_m, b_m in ov.carrier_lanes:
                pa = self._safe_img_pt(det.H_pitch_to_img, a_m, w, h)
                pb = self._safe_img_pt(det.H_pitch_to_img, b_m, w, h)
                if pa and pb:
                    cv2.line(canvas, pa, pb, (255, 229, 0), 2, cv2.LINE_AA)
            for a_m, b_m, gap_m in ov.exposed_gaps:
                pa = self._safe_img_pt(det.H_pitch_to_img, a_m, w, h)
                pb = self._safe_img_pt(det.H_pitch_to_img, b_m, w, h)
                if pa and pb:
                    cv2.line(canvas, pa, pb, (50, 50, 255), 3, cv2.LINE_AA)
                    mid = ((pa[0] + pb[0]) // 2, (pa[1] + pb[1]) // 2)
                    cv2.putText(canvas, f"GAP {gap_m:.0f}m", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 255), 2, cv2.LINE_AA)

        for obj in det.players + det.goalkeepers:
            if not (np.isfinite(obj.foot_px[0]) and np.isfinite(obj.foot_px[1])):
                continue
            col = self.col_a if obj.team_id == 1 else self.col_b
            fx, fy = int(round(obj.foot_px[0])), int(round(obj.foot_px[1]))
            cv2.ellipse(canvas, (fx, fy), (14, 6), 0, 0, 360, col, 2, cv2.LINE_AA)
            if st and st.carrier_track_id == obj.track_id:
                cv2.ellipse(canvas, (fx, fy), (20, 9), 0, 0, 360, (255, 255, 255), 2, cv2.LINE_AA)
            lbl = obj.canonical_role or (f"#{obj.track_id}" if obj.track_id >= 0 else "P")
            cv2.putText(canvas, lbl, (fx - 12, fy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

        for ref in det.referees:
            if not (np.isfinite(ref.foot_px[0]) and np.isfinite(ref.foot_px[1])):
                continue
            fx, fy = int(round(ref.foot_px[0])), int(round(ref.foot_px[1]))
            cv2.ellipse(canvas, (fx, fy), (11, 5), 0, 0, 360, (0, 235, 255), 1, cv2.LINE_AA)

        if det.ball is not None and np.isfinite(det.ball.foot_px[0]) and np.isfinite(det.ball.foot_px[1]):
            bx, by = int(round(det.ball.foot_px[0])), int(round(det.ball.foot_px[1]))
            self._ball_trail.append((bx, by))
            pts_t = list(self._ball_trail)
            for i in range(1, len(pts_t)):
                cv2.line(canvas, pts_t[i - 1], pts_t[i], (0, 220, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, (bx, by), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (bx, by), 9, (0, 210, 255), 2, cv2.LINE_AA)

        if det.is_tactical_view:
            self._draw_2d_radar(canvas, det, st, ov)
        self._draw_hud_banner(canvas, det, st)
        return canvas

    def open_stream(self, output_video_path: Path, width: int, height: int, out_fps: float) -> None:
        """Open single-pass H.264 pipe writer for windowed full-match streaming."""
        self.close_stream()
        self._stream_w = int(width)
        self._stream_h = int(height)
        self._stream_writer = _H264PipeWriter(output_video_path, self._stream_w, self._stream_h, max(4.0, float(out_fps)))

    def write_window_frames(
        self,
        encoded_frames: List[Tuple[int, bytes]],
        detections_by_idx: Dict[int, FrameDetections],
        frame_states: Dict[int, FramePossessionState],
        overlays: Dict[int, FrameNetworkOverlay],
        key_frame_idxs: Optional[Set[int]] = None,
        highlight_only: bool = False,
    ) -> int:
        """Decode buffered window JPEGs, annotate, and pipe directly to H.264 encoder."""
        if self._stream_writer is None:
            return 0
        written = 0
        for f_idx, jpg_bytes in encoded_frames:
            det = detections_by_idx.get(f_idx)
            if det is None:
                continue
            ov = overlays.get(det.frame_idx)
            if highlight_only:
                is_key = (key_frame_idxs is not None and f_idx in key_frame_idxs) or (
                    ov is not None and len(ov.exposed_gaps) > 0
                )
                if not is_key:
                    continue
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            st = frame_states.get(det.frame_idx)
            canvas = self._compose_annotated_frame(frame, det, st, ov, self._stream_w, self._stream_h)
            self._stream_writer.write(canvas)
            written += 1
        return written

    def close_stream(self) -> None:
        """Flush and close streaming H.264 pipe writer."""
        if self._stream_writer is not None:
            self._stream_writer.close()
            self._stream_writer = None

    def render(
        self,
        source_video_path: str,
        output_video_path: Path,
        detections_by_idx: Dict[int, FrameDetections],
        frame_states: Dict[int, FramePossessionState],
        overlays: Dict[int, FrameNetworkOverlay],
        max_source_frame: int,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Path:
        """Stream source video, render annotations on sampled frames, and encode H.264 MP4."""
        cap = cv2.VideoCapture(source_video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not reopen source video: {source_video_path}")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 960)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 540)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        sorted_idxs = sorted(detections_by_idx.keys())
        stride = max(1, sorted_idxs[1] - sorted_idxs[0]) if len(sorted_idxs) >= 2 else 1
        out_fps = max(4.0, src_fps / float(stride))

        writer = _H264PipeWriter(output_video_path, w, h, out_fps)
        total_render = max(1, len(detections_by_idx))
        rendered_n = 0
        try:
            idx = 0
            while idx <= max_source_frame:
                ok, frame = cap.read()
                if not ok:
                    break
                det = detections_by_idx.get(idx)
                if det is None:
                    idx += 1
                    continue

                st = frame_states.get(det.frame_idx)
                ov = overlays.get(det.frame_idx)
                canvas = self._compose_annotated_frame(frame, det, st, ov, w, h)

                writer.write(canvas)
                rendered_n += 1
                if progress_callback is not None and (rendered_n % 50 == 0 or rendered_n == total_render):
                    progress_callback(rendered_n, total_render)
                idx += 1
        finally:
            cap.release()
            writer.close()

        return output_video_path
