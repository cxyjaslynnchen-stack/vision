import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import yaml


SOURCES = {"train": "video02", "val": "video01", "test": "video03"}


def build_dataset(frames, labels, output):
    if output.exists():
        raise FileExistsError(f"输出目录已经存在，请指定一个新目录：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        for split, video in SOURCES.items():
            # LabelImg 工作目录按视频分组，提交包内的标签按 train/val/test 分组。
            folder = labels / video
            if not folder.is_dir():
                folder = labels / split
            selected = sorted(folder.glob(f"{video}_*.txt"))
            if not selected:
                raise ValueError(f"缺少 {video} 的标签：{folder}")
            image_dir = staged / "images" / split
            label_dir = staged / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            for label in selected:
                shutil.copy2(frames / video / (label.stem + ".jpg"), image_dir)
                shutil.copy2(label, label_dir)
            print(f"{split}：{video}，{len(selected)} 张")
        config = {
            "path": Path(os.path.relpath(output)).as_posix(),
            "train": "images/train", "val": "images/val", "test": "images/test",
            "names": {0: "cat", 1: "mickey"},
        }
        (staged / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按来源视频划分，用标注文件名筛选有效帧")
    parser.add_argument("--frames", type=Path, default=Path("work/frames"))
    parser.add_argument("--labels", type=Path, default=Path("dataset/labels"))
    parser.add_argument("--output", type=Path, default=Path("work/dataset"))
    args = parser.parse_args()
    build_dataset(args.frames, args.labels, args.output)
