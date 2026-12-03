import argparse
import json
import os
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description="在第三段视频的独立测试帧上评估")
    parser.add_argument("--weights", default="runs/train/weights/best.pt")
    parser.add_argument("--name", default="reproduce_test")
    args = parser.parse_args()
    model = YOLO(args.weights)
    metrics = model.val(
        data="dataset/data.yaml", split="test", imgsz=640, batch=8, workers=0,
        device=0 if torch.cuda.is_available() else "cpu", conf=0.001, iou=0.7,
        project=str(ROOT / "runs"), name=args.name, plots=True,
    )
    keys = ["precision", "recall", "mAP50", "mAP50-95"]
    report = {"split": "test", "source": "video03", "images": len(list((ROOT / "dataset/images/test").glob("*.jpg")))}
    report["all"] = dict(zip(keys, map(float, metrics.mean_results())))
    report["classes"] = {
        model.names[int(class_id)]: dict(zip(keys, map(float, metrics.class_result(index))))
        for index, class_id in enumerate(metrics.ap_class_index)
    }
    output = Path(metrics.save_dir) / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)
