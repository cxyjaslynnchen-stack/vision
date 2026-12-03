import argparse
from pathlib import Path

import cv2


def extract(video, destination):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            raise ValueError(f"无法读取视频或帧率：{video}")
        interval = max(1, round(fps))
        folder = destination / video.stem
        folder.mkdir(parents=True, exist_ok=True)
        frame_id = 0
        saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_id % interval == 0:
                filename = folder / f"{video.stem}_{frame_id:06d}.jpg"
                encoded, jpg = cv2.imencode(".jpg", frame)
                if not encoded:
                    raise RuntimeError(f"无法保存 {filename}")
                jpg.tofile(str(filename))
                saved += 1
            frame_id += 1
        print(f"{video.name}：每隔 {interval} 帧保存一张，共 {saved} 张")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按视频帧率每约 1 秒抽取一帧")
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("work/frames"))
    args = parser.parse_args()
    for video in args.videos:
        extract(video, args.output)
