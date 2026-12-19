import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.cache' / 'ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('YOLO_OFFLINE', 'true')

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='微调 AquaVision 数字检测模型')
    parser.add_argument('--weights', type=Path, default=ROOT / 'models' / 'yolo11n.pt')
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'data_baseline.yaml')
    parser.add_argument('--device', default='0', help='CUDA index or cpu')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--name', default='yolo11n_768')
    parser.add_argument('--epochs', type=int, default=70)
    parser.add_argument('--patience', type=int, default=14)
    parser.add_argument('--lr0', type=float, default=0.001)
    parser.add_argument('--warmup-bias-lr', type=float, default=0.1)
    parser.add_argument('--project', type=Path, default=OUT / 'runs')
    parser.add_argument('--no-amp', action='store_true')
    args = parser.parse_args()
    weights, data = args.weights.resolve(strict=True), args.data.resolve(strict=True)
    # The built-in AMP check loads the original local YOLO11n by its basename.
    project = args.project.resolve()
    reference = ROOT / 'models' / 'yolo11n.pt'
    os.chdir(reference.parent if reference.is_file() else weights.parent)
    model = YOLO(str(weights))
    model.train(
        data=str(data), project=str(project), name=args.name,
        epochs=args.epochs, patience=args.patience, imgsz=768, batch=args.batch, device=args.device,
        workers=0, seed=42, deterministic=True, amp=not args.no_amp,
        optimizer='AdamW', lr0=args.lr0, lrf=0.05, cos_lr=True,
        weight_decay=0.0007, warmup_epochs=2.0, warmup_bias_lr=args.warmup_bias_lr,
        fliplr=0.0, flipud=0.0, degrees=10.0,
        translate=0.06, scale=0.22, hsv_h=0.012, hsv_s=0.2, hsv_v=0.24,
        mosaic=0.2, close_mosaic=10, mixup=0.0, copy_paste=0.0,
        plots=True, val=True, save=True,
    )


if __name__ == '__main__':
    main()
