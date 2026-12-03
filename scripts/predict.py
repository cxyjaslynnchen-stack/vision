import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def annotate(source, output, weights, ffmpeg, encoder):
    if source.resolve() == output.resolve():
        raise ValueError("输入和输出须使用不同的文件名")
    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or fps <= 0:
            raise ValueError(f"视频读取失败：{source}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            encoded = Path(temp) / "encoded.mp4"
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", str(fps), "-i", "pipe:0", "-i", str(source),
                "-map", "0:v:0", "-map", "1:a:0?", "-c:v", encoder,
                "-b:v", "3200k", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-b:a", "128k", "-movflags", "+faststart", str(encoded),
            ]
            count = 0
            with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        result = model.predict(frame, imgsz=640, conf=0.25, iou=0.7, device=device, verbose=False)[0]
                        annotated = result.plot(labels=True, conf=True, line_width=3)
                        process.stdin.write(annotated.tobytes())
                        count += 1
                        if count % 200 == 0:
                            print(f"已完成 {count} 帧", flush=True)
                finally:
                    process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError("FFmpeg 编码失败")
            if count == 0:
                raise RuntimeError("输入视频没有可解码的视频帧")
            os.replace(encoded, output)
        print(f"已保存 {count} 帧，{width} × {height}，{fps:.3f} fps：{output}")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="输出带类别、置信度和检测框的 MP4 视频")
    parser.add_argument("--source", type=Path, default=ROOT / "videos/new_video.mp4")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/reproduce_video/new_video.mp4")
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/train/weights/best.pt")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg 可执行文件路径")
    parser.add_argument("--encoder", default="libx264", help="FFmpeg 的 H.264 编码器")
    args = parser.parse_args()
    annotate(args.source, args.output, args.weights, args.ffmpeg, args.encoder)
