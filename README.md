# vision

[视觉综合考核：AquaVision 水下数字检测](aquavision-digits/README.md)

[第三次作业：猫与米老鼠玩偶的 YOLO11n 目标检测](vision-yolo/README.md)

使用电脑摄像头拍照，通过 NumPy 和 OpenCV 完成像素操作、通道处理、椒盐噪声与中值滤波，并使用官方棋盘图片完成相机标定。

## 环境与运行

- 操作系统：Windows
- 环境工具：uv 0.11.6，项目环境为 `.venv`
- Python：3.13.3
- NumPy：2.4.4
- opencv-python：4.13.0.92

本次选择 uv 为作业建立独立 Python 环境，依赖版本保存在 `requirements.txt`。安装 uv 可参考[官方说明](https://docs.astral.sh/uv/getting-started/installation/)。

**以下命令均在仓库根目录执行，不要先进入 src 文件夹。**

```powershell
uv venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

在 VS Code 中打开整个仓库文件夹，通过 `Python: Select Interpreter` 选择 `.venv\Scripts\python.exe`。

```text
vision/
├── README.md
├── .gitignore
├── requirements.txt
├── src/
│   ├── capture.py
│   ├── image_process.py
│   └── calibration.py
├── data/
│   ├── photo.jpg
│   └── calibration/
└── results/
```

`.venv/` 和 `__pycache__/` 已在 `.gitignore` 中排除，不随仓库上传。

## 1. 拍照

```powershell
.\.venv\Scripts\python.exe .\src\capture.py
```

点击预览窗口，在英文输入状态下按小写 `s` 保存当前画面，按 `q` 退出。打开摄像头或读取画面失败时会打印提示；退出时释放摄像头并关闭窗口。

照片保存为 `data/photo.jpg`，后续处理结果均写入 `results/`。

![摄像头原图](data/photo.jpg)

## 2. 数组与通道操作

```powershell
.\.venv\Scripts\python.exe .\src\image_process.py
```

原图的 `shape` 为 `(480, 640, 3)`，即高 480、宽 640、3 个通道；`dtype` 为 `uint8`。

| 操作 | 选取位置或结果 |
|---|---|
| 查看像素 | `(u, v) = (320, 240)`，`img[v, u] = [159, 154, 156]` |
| 切片裁剪 | `img[120:360, 160:480]`，结果为 `(240, 320, 3)` |
| 局部改红 | 用 `.copy()` 创建副本，将行、列均为 `50:150` 的区域设为 `[0, 0, 255]` |
| 仅 B、仅 G、仅 R | 其余两个通道设为零，形状仍为 `(480, 640, 3)` |
| 灰度转换 | 使用 `COLOR_BGR2GRAY`，形状变为 `(480, 640)` |

坐标从 0 开始，切片包含起点、不包含终点。像素访问先写行 `v`，再写列 `u`。

裁剪结果：

![裁剪结果](results/crop.jpg)

六图对比的排列顺序如下。拼接前，将灰度图转为三通道；六张图的高、宽均相同。

| 左 | 中 | 右 |
|---|---|---|
| 原图 | 局部改红 | 仅 B |
| 仅 G | 仅 R | 灰度图 |

![数组与通道操作对比](results/channels_comparison.png)

**简答：OpenCV 彩色图像的通道顺序是 B、G、R，即蓝、绿、红。** 仅保留一个颜色通道的三张图仍是三通道彩色图，灰度图则是二维数组。

## 3. 椒盐噪声与中值滤波

本节与上一节使用同一个 `image_process.py`，运行一次即可生成全部处理结果。

- 在灰度图副本上添加椒盐噪声，随机种子固定为 `42`。
- 随机选择不重复的 5% 像素，共 15360 个位置，其中一半设为 0，另一半设为 255。
- 5% 指选取位置的比例；若原来的值已是对应的 0 或 255，该位置的数值不会发生变化。
- 分别使用 `cv2.medianBlur(noisy, 3)` 和 `cv2.medianBlur(noisy, 9)`，对应 3×3 和 9×9 邻域。

整体对比和局部对比均按下面的顺序排列：

| 左 | 右 |
|---|---|
| 添加噪声前的灰度图 | 含噪图 |
| 3×3 中值滤波 | 9×9 中值滤波 |

![滤波整体对比](results/filter_comparison.png)

局部区域为 `u=360:520、v=20:180`，大小为 160×160；四张图取相同区域，再用最近邻插值将宽、高各放大 3 倍。

![滤波局部放大对比](results/filter_zoom.png)

**简答：** 3×3 中值滤波去除了大部分椒盐噪点，同时保留了较多栅格条纹。核增大到 9×9 后，图像更平滑，但细条纹和边缘明显模糊，部分细节丢失。

## 4. 相机标定

```powershell
.\.venv\Scripts\python.exe .\src\calibration.py
```

使用 [OpenCV 官方仓库 samples/data](https://github.com/opencv/opencv/tree/4.x/samples/data) 中的 13 张编号棋盘图片：`left01.jpg` 至 `left09.jpg`、`left11.jpg` 至 `left14.jpg`。官方没有 `left10.jpg`；未使用 `right*.jpg`，也未混入书本场景的 `left.jpg`。图片来源和文件校验值记录在 [SOURCES.json](data/calibration/SOURCES.json)。

棋盘内角点为 **9 列、6 行，共 54 个**。用 `findChessboardCorners` 检测后，再用 `cornerSubPix` 优化；本次成功检测 **13/13 张**，这些图片全部参与标定。

用 NumPy 生成棋盘三维点：`Z=0`，相邻角点间距为 1 个棋盘单位，按对应顺序与二维角点配对。图片分辨率为 **640×480**，传入标定函数的尺寸是 `(宽, 高) = (640, 480)`。

下面展示三张角点图，其余标注图也保存在 `results/` 中。

| left01 | left06 | left12 |
|---|---|---|
| <img src="results/corners_left01.png" width="240" alt="left01 角点"> | <img src="results/corners_left06.png" width="240" alt="left06 角点"> | <img src="results/corners_left12.png" width="240" alt="left12 角点"> |

内参矩阵：

```text
[[532.826925   0.       342.487137]
 [  0.       532.945715 233.856215]
 [  0.         0.         1.      ]]
```

畸变系数按 `[k1, k2, p1, p2, k3]` 排列：

```text
[-0.280881  0.025172  0.001217 -0.000135  0.163447]
```

`cv2.calibrateCamera` 返回的 **RMS 重投影误差为 0.195431 像素**。内参、畸变系数、图片分辨率和 RMS 已保存到 [camera_params.npz](results/camera_params.npz)，对应键为 `camera_matrix`、`dist_coeffs`、`image_size`、`rms`。

使用 `cv2.undistort` 处理 `left12.jpg`。下图左侧为原图，右侧为去畸变结果；两张图保持相同尺寸。

![去畸变前后对比](results/undistort_comparison.png)

**简答：** `fx、fy` 分别是以像素为单位的水平、竖直方向焦距；`cx、cy` 是主点在图像中的横、纵像素坐标。

这些参数属于官方数据集对应的相机，不能直接用于自己电脑摄像头的准确校正。本次未使用棋盘单位推算实际米制距离。

## 参考资料

- [OpenCV 摄像头采集](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html)
- [OpenCV 图像基础操作](https://docs.opencv.org/4.x/d3/df2/tutorial_py_basic_ops.html)
- [NumPy 索引与切片](https://numpy.org/doc/stable/user/basics.indexing.html)
- [OpenCV 图像平滑](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html)
- [OpenCV 相机标定](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
