"""
Tactical Camera Match Summary & Team Network Vision Package.

Provides pretrained football object detection, ByteTrack multi-object tracking,
hybrid kit-color team extraction, 2D metric pitch homography, possession/pass/network
analytics, attack/defense shape profiling, H.264 annotated video rendering,
and sequential SLM coaching synthesis.
"""

from vision.schemas import (
    AnalyzeVideoRequest,
    DetectorBenchmarkItem,
    DetectorCompareRequest,
    DetectorCompareResponse,
    TacticalMatchAnalysisResult,
    VideoUploadResponse,
    VisionJobStatusResponse,
)

__all__ = [
    "AnalyzeVideoRequest",
    "DetectorBenchmarkItem",
    "DetectorCompareRequest",
    "DetectorCompareResponse",
    "TacticalMatchAnalysisResult",
    "VideoUploadResponse",
    "VisionJobStatusResponse",
]
