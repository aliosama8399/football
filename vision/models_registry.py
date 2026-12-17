"""
Pretrained Football Computer Vision Model Registry & Lazy Downloader.

Supports:
  1. `football_yolo11m` : martinjolif/yolo-football-player-detection (HF, YOLOv11m)
  2. `nafie_soccernet`  : Mostafa-Nafie/Football-Object-Detection (GitHub, YOLOv8m)
  3. `coco_baseline`    : Standard MS COCO Ultralytics YOLO (for empirical comparison)
  4. `pitch_keypoints`  : martinjolif/yolo-football-pitch-detection (HF, 32 landmarks)
"""

from __future__ import annotations

import logging
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple
import yaml

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"

CANONICAL_CLASSES = {"player", "goalkeeper", "referee", "ball", "staff"}

_DOWNLOAD_LOCK = threading.Lock()


def load_vision_config() -> Dict[str, Any]:
    """Load vision/config.yaml safely."""
    if not CONFIG_PATH.exists():
        return {}
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def get_weights_dir() -> Path:
    cfg = load_vision_config()
    rel = cfg.get("models", {}).get("weights_dir", "models/weights/vision")
    path = ROOT_DIR / rel
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download_url(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "FootballTacticalVision/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp_dest.replace(dest)
    return dest


def resolve_detector_weights(model_key: str) -> Tuple[str, str, str]:
    """
    Resolve local checkpoint path (downloading lazily if needed) for a detector key.

    Returns:
        (checkpoint_path_or_name, label, source_description)
    """
    cfg = load_vision_config().get("models", {})
    weights_dir = get_weights_dir()

    if model_key == "coco_baseline":
        coco_name = cfg.get("coco_baseline", {}).get("weights_name", "yolo11n.pt")
        local_coco = weights_dir / coco_name
        target = str(local_coco if local_coco.exists() else coco_name)
        return target, "MS COCO Baseline (YOLOv11n)", "Ultralytics MS COCO 80-class"

    with _DOWNLOAD_LOCK:
        if model_key == "football_yolo11m":
            meta = cfg.get("football_yolo11m", {})
            repo_id = meta.get("repo_id", "martinjolif/yolo-football-player-detection")
            filename = meta.get("filename", "yolo-football-player-detection.pt")
            local_path = weights_dir / filename
            if not local_path.exists():
                from huggingface_hub import hf_hub_download

                logger.info("Downloading pretrained football detector %s/%s ...", repo_id, filename)
                downloaded = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=str(weights_dir),
                )
                local_path = Path(downloaded)
            return (
                str(local_path),
                "Football YOLOv11m (Pretrained)",
                f"HuggingFace {repo_id}",
            )

        if model_key == "nafie_soccernet":
            meta = cfg.get("nafie_soccernet", {})
            url = meta.get(
                "url",
                "https://raw.githubusercontent.com/Mostafa-Nafie/Football-Object-Detection/main/weights/best.pt",
            )
            filename = meta.get("filename", "nafie_soccernet_yolov8m.pt")
            local_path = weights_dir / filename
            if not local_path.exists() or local_path.stat().st_size < 1_000_000:
                logger.info("Downloading Mostafa-Nafie SoccerNet weights from %s ...", url)
                _download_url(url, local_path)
            return (
                str(local_path),
                "Mostafa-Nafie SoccerNet YOLOv8m",
                "GitHub Mostafa-Nafie/Football-Object-Detection",
            )

    raise ValueError(f"Unsupported detector model key: '{model_key}'")


def resolve_pitch_keypoint_weights() -> Path:
    """Resolve local checkpoint path for the 32-keypoint football pitch pose model."""
    cfg = load_vision_config().get("models", {}).get("pitch_keypoints", {})
    weights_dir = get_weights_dir()
    repo_id = cfg.get("repo_id", "martinjolif/yolo-football-pitch-detection")
    filename = cfg.get("filename", "yolo-football-pitch-detection.pt")
    local_path = weights_dir / filename

    with _DOWNLOAD_LOCK:
        if not local_path.exists():
            from huggingface_hub import hf_hub_download

            logger.info("Downloading football pitch keypoint model %s/%s ...", repo_id, filename)
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(weights_dir),
            )
            local_path = Path(downloaded)
    return local_path


def map_raw_class_to_canonical(model_key: str, raw_cls_id: int, raw_name: str) -> str:
    """
    Normalize detector-specific class IDs/names to canonical football roles:
      player | goalkeeper | referee | ball | staff | ignore
    """
    name = (raw_name or "").strip().lower().replace("_", " ").replace("-", " ")

    if model_key == "coco_baseline":
        if raw_cls_id == 0 or name == "person":
            return "player"
        if raw_cls_id == 32 or "ball" in name:
            return "ball"
        return "ignore"

    if model_key == "nafie_soccernet":
        # Nafie SoccerNet model: 0=Player, 1=Goalkeeper, 2=Ball, 3=Main referee, 4=Side referee, 5=Staff
        nafie_map = {
            0: "player",
            1: "goalkeeper",
            2: "ball",
            3: "referee",
            4: "referee",
            5: "staff",
        }
        if raw_cls_id in nafie_map and (not name or name.isdigit()):
            return nafie_map[raw_cls_id]

    if "ball" in name:
        return "ball"
    if "goal" in name or name == "gk":
        return "goalkeeper"
    if "ref" in name or "linesman" in name:
        return "referee"
    if "staff" in name or "coach" in name:
        return "staff"
    if "player" in name or "person" in name:
        return "player"

    # Generic fallback by standard football YOLO ordering: 0:ball, 1:gk, 2:player, 3:referee
    fallback = {0: "player", 1: "goalkeeper", 2: "ball", 3: "referee"}
    return fallback.get(raw_cls_id, "ignore")
