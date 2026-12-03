import os
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    os.chdir(ROOT)
    model = YOLO("weights/yolo11n.pt")
    model.train(
        data="dataset/data.yaml", project=str(ROOT / "runs"), name="reproduce_train",
        epochs=50, imgsz=640, batch=8, workers=0, amp=False, seed=0, plots=True,
        device=0 if torch.cuda.is_available() else "cpu",
    )
