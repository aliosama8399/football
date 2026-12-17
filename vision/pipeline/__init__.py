"""Computer Vision pipeline modules for tactical football video analysis."""

from vision.pipeline.scene_filter import SceneAndCameraGate, FrameSceneInfo
from vision.pipeline.detector_tracker import (
    FootballDetectorTracker,
    FrameDetections,
    TrackedObject,
    benchmark_detectors_on_video,
)
from vision.pipeline.team_classifier import HybridTeamExtractor
from vision.pipeline.homography import PitchHomographyMapper

__all__ = [
    "SceneAndCameraGate",
    "FrameSceneInfo",
    "FootballDetectorTracker",
    "FrameDetections",
    "TrackedObject",
    "benchmark_detectors_on_video",
    "HybridTeamExtractor",
    "PitchHomographyMapper",
]
