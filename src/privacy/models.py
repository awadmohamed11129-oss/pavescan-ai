"""Pinned OpenCV Zoo assets. Downloads are explicit, never part of inference."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "47534e27c9851bb1128ccc0102f1145e27f23f98"
MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "privacy"
MODELS = {
    "face": (
        "face_detection_yunet",
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "plate": (
        "license_plate_detection_yunet",
        "license_plate_detection_lpd_yunet_2023mar.onnx",
        "6d4978a7b6d25514d5e24811b82bfb511d166bdd8ca3b03aa63c1623d4d039c7",
    ),
    "vehicle": (
        "object_detection_yolox",
        "object_detection_yolox_2022nov.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
}


def model_path(kind):
    _, filename, expected = MODELS[kind]
    path = MODEL_DIR / filename
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(
            f"Missing or invalid privacy model: {path}. Run python -m src.privacy.models"
        )
    return str(path)


def fetch():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for folder, filename, expected in MODELS.values():
        path = MODEL_DIR / filename
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{REVISION}/models/{folder}/{filename}"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"SHA-256 mismatch: {filename}")
        temporary = path.with_suffix(".download")
        temporary.write_bytes(data)
        temporary.replace(path)
        print(f"Verified {filename}")


if __name__ == "__main__":
    fetch()
