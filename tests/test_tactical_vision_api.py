"""
End-to-End & Unit Tests for Tactical Camera Match Summary & Team Network Pipeline.

Tests:
  1. Deterministic synthetic match trajectory unit verification:
     - HybridTeamExtractor separates 2 teams by kit color
     - PossessionAndPassTracker counts completed & progressive passes + possession %
     - TeamNetworkAnalyzer builds 10-role NetworkX graphs & detects >16m exposed gaps
     - AttackDefenseShapeAnalyzer computes formations, width, depth, hull m^2, block type
     - TacticalStrengthsWeaknessesEngine generates KPIs + evidence-backed findings
  2. FastAPI E2E route verification (isolated FastAPI app mounting vision_router + UI):
     - Generates a realistic synthetic 960x540 tactical-cam MP4 clip
     - POST /api/v1/vision/upload -> POST /api/v1/vision/analyze -> poll GET /jobs/{id}
     - Verifies full TacticalMatchAnalysisResult + SLM report + HTTP Range video streaming (206 + MP4 ftyp)
  3. UI & Purple-Ban compliance verification on GET /ui and app.js/style.css.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import List

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient

from api.routes.vision import router as vision_router
from vision.analytics.possession_passes import PossessionAndPassTracker
from vision.analytics.strengths_weaknesses import TacticalStrengthsWeaknessesEngine
from vision.analytics.tactical_shape import AttackDefenseShapeAnalyzer
from vision.analytics.team_network import TeamNetworkAnalyzer
from vision.pipeline.detector_tracker import FrameDetections, TrackedObject
from vision.pipeline.homography import PitchHomographyMapper
from vision.pipeline.team_classifier import HybridTeamExtractor

ROOT_DIR = Path(__file__).resolve().parent.parent


def _build_synthetic_tactical_video(out_path: Path, n_frames: int = 45) -> Path:
    """Create a 960x540 green-pitch tactical video with two teams and a moving ball."""
    w, h = 960, 540
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))

    # 10 Team A players (Red BGR: 20,20,230) on left/center; 10 Team B players (White/Gold BGR: 30,210,245) on right
    team_a_base = [
        (190, 140), (180, 230), (180, 310), (190, 400),
        (330, 170), (310, 270), (330, 370),
        (460, 150), (480, 270), (460, 390),
    ]
    # Deliberate wide gap in Team B defense between y=130 and y=410
    team_b_base = [
        (760, 130), (760, 410), (770, 270),
        (640, 160), (630, 250), (630, 330), (640, 410),
        (540, 180), (540, 270), (540, 360),
    ]

    # Ball moves across 4 Team A players (simulating 3 passes)
    waypoints = [
        (185, 230),
        (315, 270),
        (465, 155),
        (485, 270),
    ]

    for f_idx in range(n_frames):
        frame = np.full((h, w, 3), (34, 130, 38), dtype=np.uint8)
        # Pitch lines
        cv2.rectangle(frame, (30, 30), (w - 30, h - 30), (240, 240, 240), 2)
        cv2.line(frame, (w // 2, 30), (w // 2, h - 30), (240, 240, 240), 2)
        cv2.circle(frame, (w // 2, h // 2), 65, (240, 240, 240), 2)

        dx = int(round(6.0 * np.sin(f_idx * 0.15)))
        for px, py in team_a_base:
            cx, cy = px + dx, py
            cv2.rectangle(frame, (cx - 9, cy - 28), (cx + 9, cy - 4), (20, 20, 230), -1)
            cv2.rectangle(frame, (cx - 7, cy - 4), (cx + 7, cy + 12), (240, 240, 240), -1)
            cv2.circle(frame, (cx, cy - 33), 5, (180, 160, 150), -1)

        for px, py in team_b_base:
            cx, cy = px - dx, py
            cv2.rectangle(frame, (cx - 9, cy - 28), (cx + 9, cy - 4), (240, 210, 40), -1)
            cv2.rectangle(frame, (cx - 7, cy - 4), (cx + 7, cy + 12), (30, 30, 50), -1)
            cv2.circle(frame, (cx, cy - 33), 5, (180, 160, 150), -1)

        seg = min(len(waypoints) - 2, f_idx // 12)
        t = (f_idx % 12) / 11.0
        bx = int(round((1 - t) * waypoints[seg][0] + t * waypoints[seg + 1][0] + dx))
        by = int(round((1 - t) * waypoints[seg][1] + t * waypoints[seg + 1][1]))
        cv2.circle(frame, (bx, by), 6, (255, 255, 255), -1)

        writer.write(frame)

    writer.release()
    return out_path


def test_analytics_pipeline_unit_possession_passes_network_and_shapes() -> None:
    """Verify deterministic metric calculations across team extraction, passes, network, shapes, and S/W."""
    # Build synthetic frame image for team extractor
    frame_img = np.full((540, 960, 3), (34, 130, 38), dtype=np.uint8)
    team_a_pts = [(22.0, 12.0), (20.0, 24.0), (20.0, 44.0), (22.0, 56.0), (42.0, 22.0), (42.0, 34.0), (42.0, 46.0), (68.0, 14.0), (74.0, 34.0), (68.0, 54.0)]
    # Team B has a deliberate 24m gap in back line (y=10 vs y=34 vs y=58 -> 24m > 16m)
    team_b_pts = [(80.0, 10.0), (80.0, 34.0), (80.0, 58.0), (65.0, 16.0), (65.0, 28.0), (65.0, 40.0), (65.0, 52.0), (54.0, 20.0), (54.0, 34.0), (54.0, 48.0)]

    extractor = HybridTeamExtractor()
    sample_players: List[TrackedObject] = []
    for i, (xm, ym) in enumerate(team_a_pts):
        px, py = int(xm * 8 + 40), int(ym * 7 + 30)
        cv2.rectangle(frame_img, (px - 10, py - 30), (px + 10, py), (20, 20, 235), -1)
        sample_players.append(TrackedObject(track_id=100 + i, role="player", bbox=[px - 10, py - 30, px + 10, py], conf=0.9, foot_px=(px, py)))
    for i, (xm, ym) in enumerate(team_b_pts):
        px, py = int(xm * 8 + 40), int(ym * 7 + 30)
        cv2.rectangle(frame_img, (px - 10, py - 30), (px + 10, py), (245, 220, 40), -1)
        sample_players.append(TrackedObject(track_id=200 + i, role="player", bbox=[px - 10, py - 30, px + 10, py], conf=0.9, foot_px=(px, py)))

    for _ in range(3):
        extractor.collect_bootstrap_sample(frame_img, sample_players)
    assert extractor.fit_prototypes() is True

    # Simulate 24 frames: ball passes LCB(101) -> CDM(105) -> LW(107) -> ST(108)
    pass_seq = [team_a_pts[1]] * 6 + [team_a_pts[5]] * 6 + [team_a_pts[7]] * 6 + [team_a_pts[8]] * 6
    frames: List[FrameDetections] = []
    for idx in range(24):
        p_objs = []
        for i, (xm, ym) in enumerate(team_a_pts):
            p_objs.append(TrackedObject(track_id=100 + i, role="player", bbox=[0, 0, 10, 10], conf=0.9, foot_px=(0, 0), team_id=1, pitch_xy=(xm, ym)))
        for i, (xm, ym) in enumerate(team_b_pts):
            p_objs.append(TrackedObject(track_id=200 + i, role="player", bbox=[0, 0, 10, 10], conf=0.9, foot_px=(0, 0), team_id=2, pitch_xy=(xm, ym)))
        bx, by = pass_seq[idx]
        ball = TrackedObject(track_id=0, role="ball", bbox=[0, 0, 5, 5], conf=0.8, foot_px=(0, 0), pitch_xy=(bx, by))
        frames.append(FrameDetections(frame_idx=idx, timestamp_s=idx * 0.1, clip_id=0, is_tactical_view=True, green_ratio=0.85, players=p_objs, ball=ball))

    net = TeamNetworkAnalyzer(exposed_gap_m=16.0)
    net.assign_canonical_roles(frames)
    poss_tracker = PossessionAndPassTracker(possession_radius_m=2.8, confirm_frames=2, min_pass_dist_m=3.0, progressive_gain_m=10.0)
    poss, passes, events, states = poss_tracker.analyze(frames)
    overlays, avg_lanes = net.build_live_frame_overlays(frames, states)
    summaries = net.build_team_networks(frames, events, {1: "Arsenal", 2: "Chelsea"}, avg_lanes)
    atk, dfn = AttackDefenseShapeAnalyzer().analyze(frames, states, events, overlays)
    kpis_b, str_b, weak_b = TacticalStrengthsWeaknessesEngine.evaluate_team("Chelsea", poss[2], passes[2], summaries[2], atk[2], dfn[2])

    assert poss[1].possession_pct > 80.0
    assert passes[1].completed_passes == 3
    assert passes[1].progressive_passes >= 2
    assert len(summaries[1].nodes) == 10
    assert len(summaries[1].edges) == 3
    assert atk[1].width_m > 35.0
    assert dfn[2].hull_area_m2 > 400.0
    assert dfn[2].exposed_channels_count > 0
    assert any("16m" in w.title or "Channel" in w.title for w in weak_b)
    assert "ball_retention" in kpis_b


def test_vision_fastapi_upload_analyze_stream_and_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FastAPI E2E test: upload -> analyze (using COCO weights locally) -> poll -> stream Range H.264 MP4 -> check UI."""
    # Isolate uploads/outputs to tmp_path so tests never pollute repo workspace
    import api.services.vision_service as vs_mod

    monkeypatch.setattr(vs_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(vs_mod, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(vs_mod, "LEDGER_PATH", tmp_path / "vision_ledger.jsonl")
    vs_mod.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    vs_mod.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Mock detector predictor inside FootballDetectorTracker so test runs fast & offline without downloading external weights
    import vision.pipeline.detector_tracker as dt_mod

    class _MockDetector:
        def __init__(self, model_key="coco_baseline", **kwargs):
            self.model_key = model_key
            self.label = "Mock Detector"
            self.source = "test"

        def reset_tracker(self):
            pass

        def detect_and_track(self, frame_bgr, is_new_clip=False):
            players = []
            for i in range(10):
                px = 180 + (i % 3) * 130
                py = 130 + (i // 3) * 90
                players.append(TrackedObject(track_id=10 + i, role="player", bbox=[px - 8, py - 25, px + 8, py + 8], conf=0.85, foot_px=(px, py)))
            for i in range(10):
                px = 560 + (i % 3) * 110
                py = 130 + (i // 3) * 90
                players.append(TrackedObject(track_id=50 + i, role="player", bbox=[px - 8, py - 25, px + 8, py + 8], conf=0.85, foot_px=(px, py)))
            ball = TrackedObject(track_id=0, role="ball", bbox=[305, 215, 317, 227], conf=0.7, foot_px=(311, 221))
            return players, [], [], ball

        def release(self):
            pass

    monkeypatch.setattr(vs_mod, "FootballDetectorTracker", _MockDetector)
    monkeypatch.setattr(dt_mod, "FootballDetectorTracker", _MockDetector)

    test_app = FastAPI()
    test_app.include_router(vision_router, prefix="/api/v1")

    @test_app.get("/ui", response_class=HTMLResponse)
    async def _ui():
        return HTMLResponse((ROOT_DIR / "api" / "static" / "index.html").read_text(encoding="utf-8"))

    video_file = _build_synthetic_tactical_video(tmp_path / "synth_tactic_cam.mp4", n_frames=36)

    with TestClient(test_app) as client:
        # 1. Upload video
        with open(video_file, "rb") as f:
            up_res = client.post("/api/v1/vision/upload", files={"file": ("synth_tactic_cam.mp4", f, "video/mp4")})
        assert up_res.status_code == 200, up_res.text
        up_data = up_res.json()
        assert up_data["width"] == 960
        assert up_data["height"] == 540
        video_id = up_data["video_id"]

        # 2. Trigger analysis (with pitch keypoints off so no external download required, SLM enabled using deterministic fallback if sidecar offline)
        an_res = client.post(
            "/api/v1/vision/analyze",
            json={
                "video_id": video_id,
                "team_a_name": "Red FC",
                "team_b_name": "Gold United",
                "detector_model": "football_yolo11m",
                "frame_stride": 2,
                "max_frames": 30,
                "use_pitch_keypoints": False,
                "run_slm": True,
                "render_video": True,
            },
        )
        assert an_res.status_code == 200, an_res.text
        job_id = an_res.json()["job_id"]

        # 3. Poll until SUCCESS
        final_job = None
        for _ in range(300):
            poll_res = client.get(f"/api/v1/vision/jobs/{job_id}")
            assert poll_res.status_code == 200
            final_job = poll_res.json()
            if final_job["status"] in ("SUCCESS", "FAILED"):
                break
            time.sleep(0.2)

        assert final_job is not None
        assert final_job["status"] == "SUCCESS", final_job.get("error")
        res = final_job["result"]
        assert res["team_a"]["team_name"] == "Red FC"
        assert res["team_b"]["team_name"] == "Gold United"
        assert res["team_a"]["possession"]["possession_pct"] + res["team_b"]["possession"]["possession_pct"] == pytest.approx(100.0, abs=0.5)
        assert len(res["team_a"]["network"]["nodes"]) >= 3
        assert res["team_a"]["attack_shape"]["formation"] != ""
        assert res["team_b"]["defense_shape"]["block_type"] in ("High Press", "Mid-Block", "Low-Block")
        assert len(res["slm_tactical_report"]) > 100
        assert res["annotated_video_url"] == f"/api/v1/vision/jobs/{job_id}/video"

        # 4. Stream annotated MP4 with HTTP Range header (206 Partial Content + MP4 ftyp header)
        vid_res = client.get(res["annotated_video_url"], headers={"Range": "bytes=0-1023"})
        assert vid_res.status_code in (200, 206)
        assert b"ftyp" in vid_res.content[:64]

        # 5. Check UI includes vision-tab & zero purple hex codes in our newly added UI styles
        ui_res = client.get("/ui")
        assert ui_res.status_code == 200
        assert "vision-tab" in ui_res.text
        assert "TACTICAL CAM" in ui_res.text


def test_ui_no_purple_and_no_cli_runner() -> None:
    """Verify Purple Ban in vision UI additions, dropdown team controls, and no CLI runner."""
    assert not (ROOT_DIR / "vision" / "run_analysis.py").exists()
    css_text = (ROOT_DIR / "api" / "static" / "style.css").read_text(encoding="utf-8")
    vision_css = css_text.split("Tactical Camera Vision Tab")[-1]
    assert not re.search(r"#(?:[89a-f][0-9a-f][0-4][0-9a-f][89a-f][0-9a-f]|a855f7|8b5cf6|6366f1|9333ea)", vision_css, re.I)
    html_text = (ROOT_DIR / "api" / "static" / "index.html").read_text(encoding="utf-8")
    assert '<select id="vision-league-select"' in html_text
    assert '<select id="vision-team-a"' in html_text
    assert '<select id="vision-team-b"' in html_text
    assert '<input type="text" id="vision-team-a"' not in html_text


def test_pitch_homography_32_keypoints_and_corner_smoothing() -> None:
    """Verify corrected 32-keypoint layout accuracy and 4-corner spike rejection."""
    from vision.pipeline.homography import CANONICAL_32_KEYPOINTS_M

    # Realistic 1280x720 tactical pitch perspective projection
    pitch_quad = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]], dtype=np.float32)
    img_quad = np.array([[220.0, 140.0], [1060.0, 140.0], [1210.0, 650.0], [70.0, 650.0]], dtype=np.float32)
    H_true_p2i = cv2.getPerspectiveTransform(pitch_quad, img_quad).astype(np.float64)
    H_true_i2p = cv2.getPerspectiveTransform(img_quad, pitch_quad).astype(np.float64)

    indices = [0, 9, 13, 15, 16, 17, 24, 30, 31]
    dst_m = CANONICAL_32_KEYPOINTS_M[indices]
    src_px = cv2.perspectiveTransform(dst_m.reshape(-1, 1, 2).astype(np.float64), H_true_p2i).reshape(-1, 2)

    H_est = PitchHomographyMapper._validate_homography_from_pairs(src_px, dst_m, (720, 1280, 3))
    assert H_est is not None

    proj_31 = PitchHomographyMapper.project_point(H_est, (float(src_px[-1, 0]), float(src_px[-1, 1])))
    assert abs(proj_31[0] - 61.65) < 0.5
    assert abs(proj_31[1] - 34.0) < 0.5

    mapper = PitchHomographyMapper(use_pitch_keypoints=False, ema_alpha=0.25)
    mapper._last_source = "keypoints"
    mapper._last_H = mapper.smooth_keypoint_homography(H_true_i2p, (720, 1280, 3))

    # Inject a corrupted 25m translation jump -> must be rejected on first spike
    corrupted_quad = pitch_quad + np.array([25.0, 15.0], dtype=np.float32)
    H_spike = cv2.getPerspectiveTransform(img_quad, corrupted_quad).astype(np.float64)
    H_after = mapper.smooth_keypoint_homography(H_spike, (720, 1280, 3))
    assert mapper._rejected_streak == 1
    np.testing.assert_allclose(H_after, mapper._last_H, atol=1e-6)


def test_detector_person_dedup_and_coasting() -> None:
    """Verify class-agnostic overlapping box suppression and 3-frame track coasting."""
    from collections import Counter
    from vision.pipeline.detector_tracker import FootballDetectorTracker, _deduplicate_person_boxes

    boxes = [
        np.array([100.0, 200.0, 124.0, 260.0], dtype=np.float32),  # high-conf player
        np.array([102.0, 202.0, 125.0, 259.0], dtype=np.float32),  # overlapping referee duplicate
        np.array([300.0, 220.0, 322.0, 278.0], dtype=np.float32),  # distinct player
    ]
    d_boxes, d_confs, d_roles, _ = _deduplicate_person_boxes(
        boxes, [0.88, 0.42, 0.76], ["player", "referee", "player"], [0, 3, 0], iou_thresh=0.60
    )
    assert len(d_boxes) == 2
    assert d_roles == ["player", "player"]
    assert d_confs == [0.88, 0.76]

    tracker_inst = FootballDetectorTracker.__new__(FootballDetectorTracker)
    tracker_inst.model_key = "nafie_soccernet"
    tracker_inst.max_coast_frames = 4
    tracker_inst.bbox_ema_alpha = 0.45
    tracker_inst._track_memory = {}
    names = {0: "player"}

    # Build a confirmed track across 4 frames moving right by +4px/frame
    for step in range(4):
        x1 = 100.0 + step * 4.0
        players, _, _ = tracker_inst._apply_track_smoothing_and_coasting(
            [([x1, 200.0, x1 + 20.0, 255.0], 7, 0.85, 0)], names, (720, 1280, 3)
        )
        assert len(players) == 1 and not players[0].interpolated

    # Drop detections for 3 frames -> track 7 should coast cleanly
    for _ in range(3):
        players, _, _ = tracker_inst._apply_track_smoothing_and_coasting([], names, (720, 1280, 3))
        assert len(players) == 1
        assert players[0].track_id == 7
        assert players[0].interpolated is True


def test_live_network_mesh_temporal_stability() -> None:
    """Verify Delaunay+MST meshes stay dense & coherent while missing ball never spawns a random star."""
    from vision.analytics.possession_passes import FramePossessionState

    team_a_base = [(22.0, 12.0), (20.0, 24.0), (20.0, 44.0), (22.0, 56.0), (42.0, 22.0), (42.0, 34.0), (42.0, 46.0), (68.0, 14.0), (74.0, 34.0), (68.0, 54.0)]
    team_b_base = [(80.0, 10.0), (80.0, 34.0), (80.0, 58.0), (65.0, 16.0), (65.0, 28.0), (65.0, 40.0), (65.0, 52.0), (54.0, 20.0), (54.0, 34.0), (54.0, 48.0)]

    frames: List[FrameDetections] = []
    states = {}
    for idx in range(12):
        dx = 0.25 * idx
        p_objs = [
            TrackedObject(track_id=100 + i, role="player", bbox=[0, 0, 10, 10], conf=0.9, foot_px=(0, 0), team_id=1, pitch_xy=(xm + dx, ym))
            for i, (xm, ym) in enumerate(team_a_base)
        ] + [
            TrackedObject(track_id=200 + i, role="player", bbox=[0, 0, 10, 10], conf=0.9, foot_px=(0, 0), team_id=2, pitch_xy=(xm - 0.1 * idx, ym))
            for i, (xm, ym) in enumerate(team_b_base)
        ]
        # Ball missing & no carrier during middle frames 4..7 (simulated long flight)
        has_ball = idx < 4 or idx > 7
        ball = TrackedObject(track_id=0, role="ball", bbox=[0, 0, 5, 5], conf=0.8, foot_px=(0, 0), pitch_xy=(team_a_base[5][0] + dx, team_a_base[5][1])) if has_ball else None
        frames.append(FrameDetections(frame_idx=idx, timestamp_s=idx * 0.1, clip_id=0, is_tactical_view=True, green_ratio=0.85, players=p_objs, ball=ball))
        states[idx] = FramePossessionState(
            frame_idx=idx,
            possessing_team=1 if idx < 4 or idx > 7 else 0,
            carrier_track_id=105 if idx in (0, 1, 2, 8, 9, 10, 11) else None,
            carrier_role="CDM" if idx in (0, 1, 2, 8, 9, 10, 11) else None,
            ball_xy=ball.pitch_xy if ball else None,
        )

    net = TeamNetworkAnalyzer(exposed_gap_m=16.0)
    net.assign_canonical_roles(frames)
    overlays, _ = net.build_live_frame_overlays(frames, states)

    edge_sets = []
    for idx in range(12):
        ov = overlays[idx]
        assert len(ov.attacking_lanes) >= 9
        assert len(ov.defensive_links) >= 9
        if idx in (4, 5, 6, 7):
            assert len(ov.carrier_lanes) == 0

        atk_players = [p for p in frames[idx].players if p.team_id == 1]

        def _nearest_tid(pt: tuple[float, float]) -> int:
            return min(atk_players, key=lambda p: (p.pitch_xy[0] - pt[0]) ** 2 + (p.pitch_xy[1] - pt[1]) ** 2).track_id

        tid_edges = set()
        for a, b in ov.attacking_lanes:
            u, v = _nearest_tid(a), _nearest_tid(b)
            tid_edges.add((min(u, v), max(u, v)))
        edge_sets.append(tid_edges)

    jaccards = [
        len(edge_sets[i] & edge_sets[i + 1]) / max(1, len(edge_sets[i] | edge_sets[i + 1]))
        for i in range(11)
    ]
    assert min(jaccards) >= 0.80


def test_unlimited_max_frames_zero_and_presets_schema() -> None:
    """Verify full-match unlimited max_frames=0, sampling presets, and time-slice resolution."""
    from api.services.vision.service import TacticalVisionService
    from vision.schemas import AnalyzeVideoRequest

    req_tactical = AnalyzeVideoRequest(
        video_id="vid_90min",
        sampling_preset="full_match_tactical",
        max_frames=0,
    )
    stride, mf, s_idx, e_idx, planned, win_sz, r_mode = TacticalVisionService.resolve_sampling_plan(
        req_tactical, src_fps=25.0, src_total=135000, stream_cfg={"window_size_frames": 360, "tactical_target_hz": 5.0}
    )
    assert stride == 5
    assert mf == 0
    assert s_idx == 0 and e_idx == 134999
    assert planned == 27000
    assert win_sz == 360
    assert r_mode == "full"

    req_sliced = AnalyzeVideoRequest(
        video_id="vid_90min",
        sampling_preset="full_match_fast",
        start_minute=45.0,
        end_minute=60.0,
        render_mode="highlights",
    )
    stride_s, mf_s, s_i, e_i, planned_s, _, r_s = TacticalVisionService.resolve_sampling_plan(
        req_sliced, src_fps=30.0, src_total=180000, stream_cfg={"fast_target_hz": 3.0}
    )
    assert stride_s == 10
    assert mf_s == 0
    assert s_i == 81000 and e_i == 108000
    assert planned_s == 2701
    assert r_s == "highlights"


def test_solid_layers_repository_factory_di_cancel_and_graphql(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Repository, Provider ABC/Factory, DI singleton, Cancel endpoint, and GraphQL queries."""
    import api.dependencies as deps_mod
    import api.services.vision_service as vs_mod
    from api.graphql import schema as graphql_schema
    from strawberry.fastapi import GraphQLRouter
    from vision.providers.base import BaseDetectorProvider, get_detector_provider

    class _DummyProvider(BaseDetectorProvider):
        def __init__(self, model_key="football_yolo11m", **kwargs):
            self.model_key = model_key

        def detect_raw_batch(self, frames_bgr):
            return []

        def track_from_raw(self, res, is_new_clip=False):
            return [], [], [], None

        def detect_and_track(self, frame_bgr, is_new_clip=False):
            return [], [], [], None

        def reset_tracker(self):
            pass

        def release(self):
            pass

    prov = get_detector_provider("football_yolo11m", detector_cls=_DummyProvider)
    assert isinstance(prov, BaseDetectorProvider)

    monkeypatch.setattr(vs_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(vs_mod, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(vs_mod, "LEDGER_PATH", tmp_path / "ledger.jsonl")
    assert vs_mod.vision_job_manager.repository.uploads_dir == tmp_path / "uploads"
    assert deps_mod.get_vision_api_service() is vs_mod.vision_job_manager

    app = FastAPI()
    app.include_router(vision_router, prefix="/api/v1")
    app.include_router(GraphQLRouter(graphql_schema), prefix="/graphql")

    with TestClient(app) as client:
        # Cancel on nonexistent job returns 404
        res_404 = client.post("/api/v1/vision/jobs/vis_missing/cancel")
        assert res_404.status_code == 404

        # Cancel on active job flips cancel_event
        dummy_state = vs_mod._VisionJobState(
            job_id="vis_cancel_test",
            video_id="vid_1234",
            status="RUNNING",
            stage_index=2,
            stage_name="Streaming",
            progress_pct=25,
            processed_frames=50,
            total_frames=200,
            started_at="2026-12-16T12:00:00",
        )
        vs_mod.vision_job_manager._jobs["vis_cancel_test"] = dummy_state
        try:
            res_cancel = client.post("/api/v1/vision/jobs/vis_cancel_test/cancel")
            assert res_cancel.status_code == 200
            assert dummy_state.cancel_event.is_set() is True

            gql = client.post("/graphql", json={"query": "{ visionJobs(limit: 5) { jobId videoId status } }"})
            assert gql.status_code == 200
            jobs_list = gql.json()["data"]["visionJobs"]
            assert any(j["jobId"] == "vis_cancel_test" for j in jobs_list)
        finally:
            vs_mod.vision_job_manager._jobs.pop("vis_cancel_test", None)


def test_windowed_90min_streaming_and_halftime_side_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-window streaming pipeline, half-time side-swap detection, periods & trajectory gz output."""
    import gzip
    import threading
    import api.services.vision_service as vs_mod
    from api.repositories.vision_repo import VisionRepository
    from api.services.vision.service import RunningJobContext, TacticalVisionService
    from vision.schemas import AnalyzeVideoRequest

    monkeypatch.setattr(vs_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(vs_mod, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(vs_mod, "LEDGER_PATH", tmp_path / "ledger.jsonl")

    # 72 frames (Window 0: frames 0..35 Team A on left; Window 1: frames 36..71 Team A swaps to right)
    w, h = 960, 540
    vid_path = tmp_path / "full_match_swap.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (w, h))
    for f_idx in range(72):
        frame = np.full((h, w, 3), (34, 130, 38), dtype=np.uint8)
        cv2.rectangle(frame, (30, 30), (w - 30, h - 30), (240, 240, 240), 2)
        swapped = f_idx >= 36
        # Draw Team A (Red) on left in H1, right in H2; Team B (Blue/Gold) opposite
        for i in range(10):
            ax = (740 - (i % 3) * 110) if swapped else (180 + (i % 3) * 110)
            ay = 130 + (i // 3) * 90
            bx = (180 + (i % 3) * 110) if swapped else (740 - (i % 3) * 110)
            cv2.rectangle(frame, (ax - 9, ay - 26), (ax + 9, ay), (20, 20, 230), -1)
            cv2.rectangle(frame, (bx - 9, ay - 26), (bx + 9, ay), (240, 210, 40), -1)
        writer.write(frame)
    writer.release()

    class _HalfTimeMockDetector:
        def __init__(self, model_key="football_yolo11m", **kwargs):
            self.model_key = model_key
            self._call = 0

        def reset_tracker(self):
            pass

        def detect_and_track(self, frame_bgr, is_new_clip=False):
            swapped = self._call >= 36
            self._call += 1
            players = []
            for i in range(10):
                px = (740 - (i % 3) * 110) if swapped else (180 + (i % 3) * 110)
                py = 130 + (i // 3) * 90
                players.append(TrackedObject(track_id=10 + i, role="player", bbox=[px - 8, py - 24, px + 8, py + 4], conf=0.88, foot_px=(px, py)))
            for i in range(10):
                px = (180 + (i % 3) * 110) if swapped else (740 - (i % 3) * 110)
                py = 130 + (i // 3) * 90
                players.append(TrackedObject(track_id=50 + i, role="player", bbox=[px - 8, py - 24, px + 8, py + 4], conf=0.88, foot_px=(px, py)))
            # Ball stays near Red center-mid (x switches smoothly with Red team!)
            bx = 630 if swapped else 290
            ball = TrackedObject(track_id=0, role="ball", bbox=[bx - 5, 215, bx + 5, 225], conf=0.8, foot_px=(bx, 220))
            return players, [], [], ball

        def release(self):
            pass

    monkeypatch.setattr(vs_mod, "FootballDetectorTracker", _HalfTimeMockDetector)

    repo = VisionRepository(uploads_dir=tmp_path / "uploads", outputs_dir=tmp_path / "outputs", ledger_path=tmp_path / "ledger.jsonl")
    domain = TacticalVisionService(repo)
    req = AnalyzeVideoRequest(
        video_id="vid_swap",
        team_a_name="Red FC",
        team_b_name="Gold United",
        detector_model="football_yolo11m",
        frame_stride=1,
        max_frames=0,
        window_size_frames=36,
        use_pitch_keypoints=False,
        run_slm=False,
        render_mode="full",
    )
    out_vid_holder = []
    ctx = RunningJobContext(
        job_id="vis_ht_swap",
        cancel_event=threading.Event(),
        set_stage=lambda *a: None,
        log=lambda m: None,
        update_progress=lambda *a: None,
        set_video_output=lambda p: out_vid_holder.append(p),
    )
    res = domain.run_pipeline(ctx, vid_path, req)
    assert res is not None
    assert res.scene_summary.windows_processed == 2
    assert res.scene_summary.sampled_frames == 72
    assert res.scene_summary.halftime_side_swap_detected is True
    assert len(res.periods) >= 1
    assert out_vid_holder and out_vid_holder[0].exists() and out_vid_holder[0].stat().st_size > 1000
    traj_gz = repo.job_dir("vis_ht_swap") / "trajectories.jsonl.gz"
    assert traj_gz.exists()
    with gzip.open(traj_gz, "rt", encoding="utf-8") as gz:
        rows = gz.readlines()
    assert len(rows) == 72
    # Role positions normalized across half-time end-swap should remain spread out rather than collapsed near 52.5m
    lb = next(n for n in res.team_a.network.nodes if n.role == "LB")
    st = next(n for n in res.team_a.network.nodes if n.role == "ST")
    assert st.x_m - lb.x_m > 12.0


def test_matchup_rule_based_insights_are_distinct_for_barca_vs_madrid() -> None:
    """Verify full-match Barca vs Madrid telemetry yields distinct, archetype-accurate insights without duplicates."""
    from vision.schemas import AttackProfileMetrics, DefenseProfileMetrics, PassMetrics, PossessionMetrics, TeamNetworkSummary

    barca_args = (
        "Barca",
        PossessionMetrics(possession_pct=55.0, controlled_frames=16500, defensive_third_pct=15.0, middle_third_pct=60.6, attacking_third_pct=24.4),
        PassMetrics(total_passes=1273, completed_passes=713, pass_accuracy_pct=56.0, progressive_passes=61, final_third_entries=135, box_passes=14, turnovers=560, avg_pass_length_m=17.5),
        TeamNetworkSummary(team_name="Barca", nodes=[], edges=[], network_density=0.82, centralization_index=0.10, clustering_coefficient=0.75, primary_hub_role="RCM", open_passing_lanes_avg=3.1),
        AttackProfileMetrics(frames_observed=16500, formation="3-4-3", width_m=46.16, depth_m=27.99, hull_area_m2=840.0, defensive_line_height_m=46.0, team_centroid_x_m=58.0, team_centroid_y_m=34.0, def_mid_gap_m=11.0, mid_att_gap_m=10.5, exposed_channels_count=0, left_channel_pct=29.34, center_halfspace_pct=40.67, right_channel_pct=29.99, directness_index=0.34, counter_attack_speed_mps=4.2),
        DefenseProfileMetrics(frames_observed=13500, formation="3-4-3", width_m=43.0, depth_m=28.0, hull_area_m2=784.86, defensive_line_height_m=45.57, team_centroid_x_m=55.0, team_centroid_y_m=34.0, def_mid_gap_m=11.58, mid_att_gap_m=10.2, exposed_channels_count=6448, block_type="High Press", pressing_intensity=1.35, recovery_contraction_m2_per_s=28.0),
    )
    madrid_args = (
        "Madrid",
        PossessionMetrics(possession_pct=45.0, controlled_frames=13500, defensive_third_pct=28.0, middle_third_pct=54.1, attacking_third_pct=17.9),
        PassMetrics(total_passes=1189, completed_passes=604, pass_accuracy_pct=50.8, progressive_passes=69, final_third_entries=63, box_passes=9, turnovers=585, avg_pass_length_m=21.4),
        TeamNetworkSummary(team_name="Madrid", nodes=[], edges=[], network_density=0.80, centralization_index=0.06, clustering_coefficient=0.72, primary_hub_role="LCB", open_passing_lanes_avg=3.1),
        AttackProfileMetrics(frames_observed=13500, formation="4-3-3", width_m=42.90, depth_m=31.57, hull_area_m2=820.0, defensive_line_height_m=37.0, team_centroid_x_m=46.0, team_centroid_y_m=34.0, def_mid_gap_m=11.8, mid_att_gap_m=11.0, exposed_channels_count=0, left_channel_pct=25.12, center_halfspace_pct=55.44, right_channel_pct=19.44, directness_index=0.45, counter_attack_speed_mps=5.1),
        DefenseProfileMetrics(frames_observed=16500, formation="1-5-4", width_m=41.5, depth_m=26.5, hull_area_m2=712.38, defensive_line_height_m=34.87, team_centroid_x_m=44.0, team_centroid_y_m=34.0, def_mid_gap_m=11.63, mid_att_gap_m=10.8, exposed_channels_count=8198, block_type="Mid-Block", pressing_intensity=0.95, recovery_contraction_m2_per_s=24.0),
    )

    out = TacticalStrengthsWeaknessesEngine.evaluate_matchup(barca_args, madrid_args)
    kpis_a, s_a, w_a = out[1]
    kpis_b, s_b, w_b = out[2]

    s_titles_a = {x.title for x in s_a}
    s_titles_b = {x.title for x in s_b}
    w_titles_a = {x.title for x in w_a}
    w_titles_b = {x.title for x in w_b}

    assert s_titles_a.isdisjoint(s_titles_b), (s_titles_a, s_titles_b)
    assert w_titles_a.isdisjoint(w_titles_b), (w_titles_a, w_titles_b)
    assert any("High-Line Press" in t or "Final-Third" in t for t in s_titles_a)
    assert any("Compact Mid-Block" in t or "Central & Half-Space" in t or "Direct Vertical" in t for t in s_titles_b)
    assert any("Space-in-Behind" in t for t in w_titles_a)
    assert any("High Press" in t or "Asymmetry" in t or "Channel" in t for t in w_titles_b)
    assert kpis_a["line_discipline"] > 10.0 and kpis_b["line_discipline"] > 10.0


def test_off_pitch_managers_and_balls_filtered_by_homography() -> None:
    """Verify managers/staff outside touchlines are dropped and on-pitch balls beat off-pitch spare balls."""
    from vision.pipeline.detector_tracker import FootballDetectorTracker

    pitch_quad = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]], dtype=np.float32)
    img_quad = np.array([[180.0, 140.0], [1100.0, 140.0], [1220.0, 630.0], [60.0, 630.0]], dtype=np.float32)
    H_p2i = cv2.getPerspectiveTransform(pitch_quad, img_quad).astype(np.float64)
    H_i2p = cv2.getPerspectiveTransform(img_quad, pitch_quad).astype(np.float64)

    # Frame with green turf inside the pitch quad and dark grey stadium apron outside it
    frame = np.full((720, 1280, 3), (65, 65, 70), dtype=np.uint8)
    cv2.fillPoly(frame, [img_quad.astype(np.int32)], (34, 130, 38))

    def _to_px(xm: float, ym: float) -> tuple[float, float]:
        out = cv2.perspectiveTransform(np.array([[[xm, ym]]], dtype=np.float64), H_p2i)[0, 0]
        return (float(out[0]), float(out[1]))

    # 1. On-pitch midfielder vs off-pitch technical-area manager & behind-goal photographer
    ok_ply, xy_ply = PitchHomographyMapper.is_point_on_pitch(H_i2p, _to_px(52.5, 34.0))
    ok_mgr, _ = PitchHomographyMapper.is_point_on_pitch(H_i2p, _to_px(45.0, -3.5))
    ok_stf, _ = PitchHomographyMapper.is_point_on_pitch(H_i2p, _to_px(60.0, 72.5))
    ok_gk, xy_gk = PitchHomographyMapper.is_point_on_pitch(H_i2p, _to_px(-1.0, 34.0), allow_goal_mouth_x_m=1.8)
    ok_out_byline, _ = PitchHomographyMapper.is_point_on_pitch(H_i2p, _to_px(-1.5, 10.0), allow_goal_mouth_x_m=1.8)

    assert ok_ply and xy_ply is not None and abs(xy_ply[0] - 52.5) < 0.2
    assert ok_mgr is False
    assert ok_stf is False
    assert ok_gk and xy_gk is not None
    assert ok_out_byline is False

    assert PitchHomographyMapper.is_foot_on_turf(frame, _to_px(52.5, 34.0)) is True
    assert PitchHomographyMapper.is_foot_on_turf(frame, _to_px(45.0, -4.5)) is False

    # 2. Higher-confidence off-pitch spare ball must be rejected in favor of real on-pitch match ball
    tracker = FootballDetectorTracker.__new__(FootballDetectorTracker)
    px_prev = _to_px(40.0, 30.0)
    tracker._last_ball_px = px_prev
    tracker._prev_ball_px = px_prev
    tracker._ball_missed_frames = 0
    tracker._prev_ball_missed_frames = 0

    off_px = _to_px(55.0, 72.5)
    on_px = _to_px(52.5, 34.0)
    tracker.last_ball_candidates = [
        TrackedObject(track_id=0, role="ball", bbox=[off_px[0] - 4, off_px[1] - 4, off_px[0] + 4, off_px[1] + 4], conf=0.88, foot_px=off_px),
        TrackedObject(track_id=0, role="ball", bbox=[on_px[0] - 4, on_px[1] - 4, on_px[0] + 4, on_px[1] + 4], conf=0.45, foot_px=on_px),
    ]
    chosen, rej = tracker.select_on_pitch_ball(H_i2p, margin_x_m=1.5, margin_y_m=1.5, frame_bgr=frame, h_src="keypoints")
    assert rej == 1
    assert chosen is not None and chosen.pitch_xy is not None
    assert abs(chosen.pitch_xy[0] - 52.5) < 0.3 and abs(chosen.pitch_xy[1] - 34.0) < 0.3
    assert tracker._last_ball_px == on_px

    # 3. When only off-pitch balls remain, select_on_pitch_ball returns None without poisoning _last_ball_px
    tracker._prev_ball_px = px_prev
    tracker._prev_ball_missed_frames = 1
    tracker._last_ball_px = off_px
    tracker._ball_missed_frames = 0
    tracker.last_ball_candidates = [tracker.last_ball_candidates[0]]
    chosen_none, rej2 = tracker.select_on_pitch_ball(H_i2p, margin_x_m=1.5, margin_y_m=1.5, frame_bgr=frame, h_src="keypoints")
    assert chosen_none is None and rej2 == 1
    assert tracker._last_ball_px == px_prev
    assert tracker._ball_missed_frames == 2
