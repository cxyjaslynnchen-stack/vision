# AquaVision 水下数字检测

使用 YOLO11n 检测水下数字 0～9。验收用权重为 [models/best.pt](models/best.pt)。下视相机从黄绳起点走到终点，完整推理视频保留全部 331 帧，画面显示检测框、数字和置信度。[播放完整视频](https://github.com/cxyjaslynnchen-stack/vision/releases/download/aquavision-v1/demo.mp4) · [原始输入录像](https://github.com/cxyjaslynnchen-stack/vision/releases/download/aquavision-v1/input.mp4) · [各类样例时间点](results/demo_coverage.json)

![数字 5、6、9 同框](results/demo_frame.jpg)

## 素材与划分

素材来自任务书指定的 [AquaVision 模拟采集站](https://green-leaf-55cb.ovo-wxy07.workers.dev/)。采集覆盖不同水质、位置、距离和视角；数字 6、9 的标注框包含下划线。按采集轮次和牌序划分，最终训练集为 660 张，验证集 70 张，原测试集 71 张，额外难例集 96 张。示范录像使用独立牌序与路线。 [逐类样本统计](results/class_counts.csv) · [标注样例](results/annotation_examples.jpg) · [基础素材记录](results/base_sources.csv) · [补充难例记录](results/difficult_sources.jsonl)

配套数据包名为 `AquaVision_Dataset.zip` 和两段录像放在 [课程 Release](https://github.com/cxyjaslynnchen-stack/vision/releases/tag/aquavision-v1)。进入 `aquavision-digits/`，运行 `python scripts/download_dataset.py`，自动下载、校验和解压分卷，并将录像保存到 `videos/`。

## 环境

实测环境为 Windows、Python 3.11、PyTorch 2.8.0+cu128、Ultralytics 8.3.180 和 RTX 5060 Laptop GPU。以下命令从本作业目录（`aquavision-digits/`）运行。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 推理和评估

```powershell
.\.venv\Scripts\python.exe scripts/predict_video.py models/best.pt videos/input.mp4 --out video_inference --expected results/demo_reference.csv
.\.venv\Scripts\python.exe scripts/evaluate.py models/best.pt --data data/data.yaml --out evaluation/original_test
.\.venv\Scripts\python.exe scripts/evaluate.py models/best.pt --data data/data_stress.yaml --out evaluation/stress_test
```

验收现场仅需把输入录像路径换成老师提供的文件，并省略 `--expected`。电脑没有 CUDA 时可追加 `--device cpu`。演示视频为 1280×720、24 帧/秒，覆盖 0～9，每类已核对至少三处不同位置，156 帧正确识别了多个数字，11.33 秒可看到 5、6、9 同框。本机对该片源实测约 53.4 帧/秒，计入解码、推理、画框和写盘。

## 训练复现

采用 768 像素输入保留小目标细节，批次为 8，使用轻度颜色、旋转和缩放增强，关闭数字翻转。初训最多 70 轮，微调最多 22 轮。微调使用较低学习率 `0.00025`，早停耐心值 7。最终权重来自微调第 19 轮。可直接从随附的 `models/baseline.pt` 开始微调，也可先复现初训。 [初训曲线](results/training/initial_results.png) · [微调曲线](results/training/final_results.png)

```powershell
.\.venv\Scripts\python.exe scripts/train.py --weights models/yolo11n.pt --data data/data_baseline.yaml --name baseline
.\.venv\Scripts\python.exe scripts/train.py --weights models/baseline.pt --data data/data.yaml --name final --epochs 22 --patience 7 --lr0 0.00025
```

## 结果

| 集合 | mAP50 | mAP50–95 | 精确率 | 召回率 | 正确 / 错分类 / 漏检 / 额外框 |
|---|---:|---:|---:|---:|---:|
| 原测试集 | 98.1% | 85.9% | 94.7% | 93.7% | 89 / 4 / 2 / 1 |
| 新难例集 | 95.5% | 80.3% | 94.3% | 85.8% | 182 / 9 / 21 / 2 |

精确率和召回率使用固定置信度 0.55、匹配 IoU 0.50。NMS IoU 为 0.60。mAP 使用置信度排序计算。初版验证实验对比了 640、768、896、960 四档输入，768 的 F1 最高，单张平均处理时间 9.3 毫秒，所以后续微调沿用这一输入尺寸。 [验证对比表](results/validation_input_sizes.csv)

原测试集上仍有小目标漏检，如弱光下的 1 和浑浊画面中的 2。个别斜视小目标出现 6→8 和 9→5。改进时补采了较高机位、弱光、浑浊样本，额外难例正确数由 133 增至 182。 [原测试混淆矩阵](results/original_test/confusion_matrix.png) · [原测试逐类结果](results/original_test/digits.csv) · [典型错例对照](results/original_test/error_examples.jpg) · [原测试错例明细](results/original_test/errors.csv) · [难例混淆矩阵](results/stress_test/confusion_matrix.png) · [难例逐类结果](results/stress_test/digits.csv)
