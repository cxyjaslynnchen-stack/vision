from pathlib import Path

import cv2
import numpy as np


def save_image(path, image):
    # 用编码后的字节保存图片，避免中文路径导致保存失败。
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"图片编码失败：{path.name}")
    path.write_bytes(data.tobytes())


base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "data" / "calibration"
result_dir = base_dir / "results"
result_dir.mkdir(exist_ok=True)

board_size = (9, 6)  # 内角点列数、行数，不是方格数量
criteria = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001,
)

# 棋盘放在 Z=0 的平面上，相邻角点距离为 1 个棋盘单位。
object_template = np.zeros(
    (board_size[0] * board_size[1], 3), dtype=np.float32
)
object_template[:, :2] = np.mgrid[
    0:board_size[0], 0:board_size[1]
].T.reshape(-1, 2)

files = sorted(data_dir.glob("left[0-9][0-9].jpg"))
if not files:
    raise SystemExit("没有找到棋盘图片，请检查 data/calibration 文件夹。")

object_points = []
image_points = []
used_files = []
image_size = None
example_image = None
example_name = ""

# 逐张检测角点，只收集检测成功、分辨率相同的图片。
for file in files:
    img = cv2.imdecode(
        np.frombuffer(file.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if img is None:
        print(file.name, "：读取失败，跳过")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    current_size = (gray.shape[1], gray.shape[0])
    if image_size is not None and current_size != image_size:
        print(file.name, "：分辨率不一致，跳过")
        continue

    found, corners = cv2.findChessboardCorners(gray, board_size)
    if not found:
        print(file.name, "：没有检测到完整棋盘，跳过")
        continue

    corners_refined = cv2.cornerSubPix(
        gray, corners, (5, 5), (-1, -1), criteria
    )
    object_points.append(object_template.copy())
    image_points.append(corners_refined)
    used_files.append(file.name)
    image_size = current_size

    marked = img.copy()
    cv2.drawChessboardCorners(marked, board_size, corners_refined, found)
    save_image(result_dir / f"corners_{file.stem}.png", marked)
    print(file.name, "：检测成功，已保存角点标注图")

    # 优先用 left12 展示去畸变；如果它检测失败，就用第一张成功图片。
    if example_image is None or file.name == "left12.jpg":
        example_image = img.copy()
        example_name = file.name

print("\n图片总数：", len(files))
print("成功检测数量：", len(image_points))
if len(image_points) < 3:
    raise SystemExit("成功检测的图片少于 3 张，请先检查图片和棋盘尺寸。")

# 标定时的图像尺寸必须是（宽，高）。
rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    object_points, image_points, image_size, None, None
)

np.set_printoptions(precision=6, suppress=True)
print("图片分辨率（宽，高）：", image_size)
print("内参矩阵：\n", camera_matrix)
print("畸变系数（k1, k2, p1, p2, k3）：\n", dist_coeffs.ravel())
print(f"RMS 重投影误差：{rms:.6f} 像素")

np.savez(
    result_dir / "camera_params.npz",
    camera_matrix=camera_matrix,
    dist_coeffs=dist_coeffs,
    image_size=np.array(image_size, dtype=np.int32),
    rms=rms,
    board_size=np.array(board_size, dtype=np.int32),
    used_files=np.array(used_files),
)

# 原图和去畸变图保持同样的尺寸，放在一起比较。
undistorted = cv2.undistort(example_image, camera_matrix, dist_coeffs)
save_image(result_dir / f"undistorted_{Path(example_name).stem}.png", undistorted)

comparison = np.hstack((example_image, undistorted))
comparison = cv2.copyMakeBorder(
    comparison, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)
)
cv2.putText(
    comparison, f"Original: {example_name}", (12, 25),
    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA
)
cv2.putText(
    comparison, "Undistorted", (image_size[0] + 12, 25),
    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA
)
save_image(result_dir / "undistort_comparison.png", comparison)

summary = (
    f"图片总数：{len(files)}\n"
    f"成功检测并参与标定：{len(image_points)}\n"
    f"使用的图片：{', '.join(used_files)}\n"
    f"内角点：{board_size[0]} 列 × {board_size[1]} 行\n"
    "相邻角点间距：1 个棋盘单位，Z=0\n"
    f"图片分辨率（宽，高）：{image_size}\n\n"
    f"内参矩阵：\n{camera_matrix}\n\n"
    f"畸变系数（k1, k2, p1, p2, k3）：\n{dist_coeffs.ravel()}\n\n"
    f"RMS 重投影误差：{rms:.6f} 像素\n"
    f"去畸变示例：{example_name}，对比图左侧为原图，右侧为去畸变图。\n\n"
    "fx、fy 是以像素为单位的水平和竖直方向焦距；cx、cy 是主点的像素坐标。\n"
    "这些参数属于官方数据集对应的相机，不能直接用于本机摄像头的准确校正。\n"
)
(result_dir / "calibration_summary.txt").write_text(summary, encoding="utf-8")

print("\n参数已保存到 results/camera_params.npz")
print("标定记录已保存到 results/calibration_summary.txt")
print("去畸变对比已保存到 results/undistort_comparison.png")
