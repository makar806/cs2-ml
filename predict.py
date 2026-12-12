"""Run the V18 detector and its visible-body point model on one 1280x720 frame."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runtime"))
from p2_evaluation import load_model, observe_full, select
from point_data import THRESHOLD
from point_runtime import PointLocalizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None or image.shape != (720, 1280, 3):
        parser.error("Expected a readable 1280x720 frame.")
    detector = load_model(ROOT / "weights/v18.pt", args.device)
    point = PointLocalizer(ROOT / "weights/point.pt", args.device)
    with torch.inference_mode():
        boxes, scores, _ = observe_full(detector, image)
        detections = [
            {"box_xyxy": boxes[i].tolist(), "score": float(scores[i])}
            for i in select(boxes, scores, THRESHOLD)
        ]
        print(json.dumps(point(image, detections), allow_nan=False))


if __name__ == "__main__":
    main()
