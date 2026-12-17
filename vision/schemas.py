"""Pydantic v2 contracts for the Tactical Vision API and analytics pipeline."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class VideoUploadResponse(BaseModel):
    video_id: str
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    size_bytes: int


class AnalyzeVideoRequest(BaseModel):
    video_id: str = Field(..., min_length=4, max_length=128)
    team_a_name: str = Field(default="Team A", min_length=1, max_length=64)
    team_b_name: str = Field(default="Team B", min_length=1, max_length=64)
    detector_model: Literal["football_yolo11m", "nafie_soccernet", "coco_baseline"] = "football_yolo11m"
    sampling_preset: Literal["custom", "clip_hd", "full_match_tactical", "full_match_fast"] = "custom"
    frame_stride: int = Field(default=2, ge=1, le=30)
    max_frames: int = Field(default=450, ge=0, le=300000)
    window_size_frames: int = Field(default=360, ge=30, le=2500)
    start_minute: float = Field(default=0.0, ge=0.0, le=180.0)
    end_minute: Optional[float] = Field(default=None, ge=0.1, le=200.0)
    use_pitch_keypoints: bool = True
    run_slm: bool = True
    render_mode: Literal["full", "highlights", "none"] = "full"
    render_video: bool = True


class DetectorCompareRequest(BaseModel):
    video_id: str = Field(..., min_length=4, max_length=128)
    sample_frames: int = Field(default=20, ge=3, le=60)
    include_nafie: bool = True


class DetectorBenchmarkItem(BaseModel):
    model_key: str
    label: str
    source: str
    loaded: bool = True
    error: Optional[str] = None
    frames_evaluated: int = 0
    avg_players_per_frame: float = 0.0
    ball_detection_rate_pct: float = 0.0
    referee_gk_separated_count: int = 0
    mean_player_conf: float = 0.0
    mean_ball_conf: float = 0.0
    avg_inference_ms: float = 0.0


class DetectorCompareResponse(BaseModel):
    video_id: str
    frames_sampled: int
    benchmarks: List[DetectorBenchmarkItem]
    winner_key: str
    coco_comparison_summary: str


class PossessionMetrics(BaseModel):
    possession_pct: float
    controlled_frames: int
    defensive_third_pct: float
    middle_third_pct: float
    attacking_third_pct: float


class PassMetrics(BaseModel):
    total_passes: int
    completed_passes: int
    pass_accuracy_pct: float
    progressive_passes: int
    final_third_entries: int
    box_passes: int
    turnovers: int
    avg_pass_length_m: float


class TeamNetworkNode(BaseModel):
    id: str
    role: str
    x_m: float
    y_m: float
    touches: int
    passes_made: int
    passes_received: int
    degree_centrality: float
    betweenness_centrality: float


class TeamNetworkEdge(BaseModel):
    source: str
    target: str
    pass_count: int
    progressive_count: int
    avg_distance_m: float


class TeamNetworkSummary(BaseModel):
    team_name: str
    nodes: List[TeamNetworkNode]
    edges: List[TeamNetworkEdge]
    network_density: float
    centralization_index: float
    clustering_coefficient: float
    primary_hub_role: str
    open_passing_lanes_avg: float


class PhaseShapeMetrics(BaseModel):
    frames_observed: int
    formation: str
    width_m: float
    depth_m: float
    hull_area_m2: float
    defensive_line_height_m: float
    team_centroid_x_m: float
    team_centroid_y_m: float
    def_mid_gap_m: float
    mid_att_gap_m: float
    exposed_channels_count: int


class AttackProfileMetrics(PhaseShapeMetrics):
    left_channel_pct: float
    center_halfspace_pct: float
    right_channel_pct: float
    directness_index: float
    counter_attack_speed_mps: float


class DefenseProfileMetrics(PhaseShapeMetrics):
    block_type: str
    pressing_intensity: float
    recovery_contraction_m2_per_s: float


class StrengthWeaknessItem(BaseModel):
    category: str
    title: str
    evidence: str
    severity_or_score: float


class TeamTacticalProfile(BaseModel):
    team_id: int
    team_name: str
    kit_rgb: List[int]
    possession: PossessionMetrics
    passes: PassMetrics
    network: TeamNetworkSummary
    attack_shape: AttackProfileMetrics
    defense_shape: DefenseProfileMetrics
    kpi_scores: Dict[str, float]
    strengths: List[StrengthWeaknessItem]
    weaknesses: List[StrengthWeaknessItem]


class TacticalPeriodSummary(BaseModel):
    period_label: str
    half: int = 1
    start_s: float = 0.0
    end_s: float = 0.0
    tactical_frames: int = 0
    team_a_attack_dir: int = 1
    possession_pct_a: float = 50.0
    possession_pct_b: float = 50.0
    passes_completed_a: int = 0
    passes_completed_b: int = 0
    progressive_passes_a: int = 0
    progressive_passes_b: int = 0
    atk_formation_a: str = "N/A"
    def_formation_a: str = "N/A"
    atk_formation_b: str = "N/A"
    def_formation_b: str = "N/A"
    def_line_height_a_m: float = 0.0
    def_line_height_b_m: float = 0.0
    exposed_gaps_a: int = 0
    exposed_gaps_b: int = 0


class SceneSummaryMetrics(BaseModel):
    total_video_frames: int
    sampled_frames: int
    tactical_frames: int
    non_tactical_filtered_frames: int
    tactical_clips_count: int
    effective_fps: float
    homography_keypoint_frames: int
    homography_fallback_frames: int
    detector_used: str
    windows_processed: int = 1
    halftime_side_swap_detected: bool = False
    match_duration_analyzed_s: float = 0.0
    render_mode_used: str = "full"


class TacticalMatchAnalysisResult(BaseModel):
    job_id: str
    video_id: str
    created_at: str
    scene_summary: SceneSummaryMetrics
    team_a: TeamTacticalProfile
    team_b: TeamTacticalProfile
    periods: List[TacticalPeriodSummary] = Field(default_factory=list)
    slm_tactical_report: str
    slm_provider_used: str
    annotated_video_url: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class VisionJobStatusResponse(BaseModel):
    job_id: str
    video_id: str
    status: Literal["PENDING", "RUNNING", "SUCCESS", "FAILED", "CANCELLED"]
    stage_index: int
    total_stages: int = 7
    stage_name: str
    progress_pct: int
    processed_frames: int = 0
    total_frames: int = 0
    current_window: int = 0
    total_windows: int = 1
    fps_throughput: float = 0.0
    eta_seconds: Optional[int] = None
    started_at: str
    ended_at: Optional[str] = None
    duration_s: float = 0.0
    error: Optional[str] = None
    logs: List[str] = Field(default_factory=list)
    result: Optional[TacticalMatchAnalysisResult] = None
