# 猫与米老鼠玩偶的目标检测

用 YOLO11n 检测视频中的猫和米老鼠玩偶。三段录屏用于建库，按整段视频划分训练、验证和测试集。另一段视频用于展示模型对连续画面的检测效果。

[Bash 命令中文注释练习](bash/train.sh)

## 1. 视频采集与抽帧

建库素材由本人录屏采集，画面包含猫走近镜头、玩偶移动、手部遮挡和玩偶出画等情形。三段视频均为 720 × 1280。抽帧从第 0 帧开始，每隔 `round(fps)` 帧保存一张，约每秒一张。文件名保留视频编号及原始帧号，例如 `video02_000058.jpg`。

| 提交包中的视频 | 录屏原文件 | 帧数 | 帧率 | 抽帧间隔 | 抽取 / 保留 |
|---|---|---:|---:|---:|---:|
| [video01.mp4](videos/video01.mp4) | vedio1.mp4 | 1,051 | 30.00 fps | 30 帧 | 36 / 33 |
| [video02.mp4](videos/video02.mp4) | vedio2.mp4 | 2,618 | 58.07 fps | 58 帧 | 46 / 44 |
| [video03.mp4](videos/video03.mp4) | vedio3.mp4 | 870 | 30.00 fps | 30 帧 | 29 / 26 |

共抽取 111 张，排除 8 张片尾页，保留 103 张。新增的[推理视频原片](videos/new_video.mp4)有 992 帧，未用于训练、验证或测试集打分。

## 2. 标注与数据集划分

使用 LabelImg 绘制边界框并导出 YOLO 标签。类别编号为 `0 = cat`（猫）、`1 = mickey`（米老鼠玩偶）。每个目标写一行，依次为类别编号、框中心横坐标、框中心纵坐标、框宽、框高，后四项均按图像宽高归一化。图片与标签按主名对应。

| 集合 | 视频来源 | 图片数 | cat 标注框 | mickey 标注框 |
|---|---|---:|---:|---:|
| 训练 train | video02 | 44 | 45 | 40 |
| 验证 val | video01 | 33 | 35 | 31 |
| 测试 test | video03 | 26 | 25 | 25 |

下图叠加的是训练图 `video02_000000.jpg` 的人工标注。猫和玩偶各有一个框。完整数据位于 [dataset](dataset)，类别及路径见 [data.yaml](dataset/data.yaml)。

<img src="examples/annotation.jpg" alt="第一张训练图的人工标注，分别框出猫与米老鼠玩偶" width="330">

## 3. 环境、参数与复现

实验使用 Windows、Python 3.11.15、Ultralytics 8.3.180、PyTorch 2.8.0+cu128、OpenCV 4.12.0 和 NVIDIA GeForce RTX 5060 Laptop GPU。以下命令均在含有 `scripts`、`dataset` 的 `vision-yolo` 目录运行。从课程仓库首页开始时，先执行 `cd vision-yolo`。使用已配置的环境可以直接运行脚本。新环境可按以下命令安装依赖，视频导出另外需要支持 H.264 编码的 FFmpeg。

```powershell
python -m pip install -r requirements.txt
```

数据集已经整理好。要从原始录屏核对抽帧与分组，可运行以下两条命令。第二条按已标注图片的文件名筛选有效帧，结果写入 `work/dataset`。

```powershell
python scripts/extract_frames.py videos/video01.mp4 videos/video02.mp4 videos/video03.mp4
python scripts/split_dataset.py --frames work/frames --labels dataset/labels --output work/dataset
```

模型从 [YOLO11n 预训练权重](weights/yolo11n.pt) 初始化。训练 50 轮，输入尺寸设为 640，batch 为 8，workers 为 0，随机种子为 0，关闭混合精度训练。训练期间用第一段视频的验证指标选择权重。下列评估和推理命令默认加载本次实验保存的 [best.pt](runs/train/weights/best.pt)。复现输出写入 `runs/reproduce*`，脚本也支持通过 `--weights` 指定重新训练的权重。

```powershell
python scripts/train.py
python scripts/evaluate.py --weights runs/train/weights/best.pt
python scripts/predict.py --source videos/new_video.mp4 --output runs/reproduce_video/new_video.mp4
```

推理脚本默认调用 PATH 中的 `ffmpeg` 和 `libx264`。本次交付的视频采用 NVIDIA 的 `h264_nvenc` 编码器，保留原片音轨。需要指定程序位置时，可给推理命令追加 `--ffmpeg "FFmpeg的完整路径" --encoder h264_nvenc`。

## 4. 训练曲线与独立测试结果

训练完成后，最佳权重在 **验证集** 上的 Precision、Recall、mAP50、mAP50-95 分别为 93.8%、93.5%、95.4%、60.9%。下图记录 50 轮中的损失和验证指标。逐轮数值与验证集混淆矩阵也随包提供。[逐轮记录](runs/train/results.csv) · [验证集混淆矩阵](runs/train/confusion_matrix.png)

![50 轮训练损失和验证指标](runs/train/results.png)

下表为 **独立测试集** 的结果。评估使用第三段视频的 26 张图、50 个已标注实例，参数为 `split=test`、`imgsz=640`、`conf=0.001`、NMS IoU 0.70。mAP50 采用 0.50 的匹配 IoU 阈值，mAP50-95 对 0.50 到 0.95 的十个阈值取平均。

| 类别 | 已标注实例 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| 整体 | 50 | 92.95% | 91.60% | 90.47% | 42.37% |
| cat | 25 | 90.49% | 100.00% | 97.35% | 57.57% |
| mickey | 25 | 95.41% | 83.20% | 83.59% | 27.17% |

[测试指标原始数值](runs/test/metrics.json) · [测试集混淆矩阵](runs/test/confusion_matrix.png) · [测试集 PR 曲线](runs/test/BoxPR_curve.png)

## 5. 新视频推理与误差分析

对新增视频逐帧推理，置信度阈值为 0.25，NMS IoU 为 0.70。输出视频保留全部 992 帧，在检测框旁显示类别名和置信度。[完整检测视频（MP4，约 33 秒）](runs/predict/new_video.mp4)

![同一推理视频在第 2、9、18 秒的检测结果](examples/prediction.jpg)

- **00:02**，画面中央的猫和前方的玩偶都被识别，置信度分别为 0.90 和 0.55。
- **00:09**，猫仍被识别，前景的纸巾盒也被误判为猫，置信度为 0.48。
- **00:18**，玩偶只在画面左边缘露出一部分，模型漏检了它。玩偶的测试集 mAP50 为 83.59%，在更严格的 mAP50-95 下为 27.17%，说明其定位精度仍有改进空间。

本次训练和评估沿用了原标注。复核时发现少量混标及遮挡目标漏标，例如测试帧 `video03_000270` 中猫框被标为玩偶，指标也受这些误差影响。下一轮优先复核这类标注，再补采玩偶在画面边缘、被遮挡的样本，以及纸巾盒单独入镜的背景样本，比较玩偶召回率和纸巾盒误检的变化。
