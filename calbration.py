from pathlib import Path

import cv2
import numpy as np

board_size = (9, 6)
criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# 棋盘上的三维坐标：Z=0，相邻角点间距为 1 个棋盘单位。
object_template = np.zeros((9 * 6, 3), dtype=np.float32)
object_template[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)

object_points = []
image_points = []
Path("results").mkdir(exist_ok=True)

for file in sorted(Path("data/calibration").glob("left*.jpg")):
    img = cv2.imread(str(file))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, board_size)

    if found:
        corners_refined = cv2.cornerSubPix(
            gray, corners, (5, 5), (-1, -1), criteria
        )
        object_points.append(object_template.copy())
        image_points.append(corners_refined)

        marked = img.copy()
        cv2.drawChessboardCorners(marked, board_size, corners_refined, found)
        cv2.imwrite(f"results/corners_{file.stem}.png", marked)

print("成功检测数量：", len(image_points))

# 图像尺寸按（宽，高）传入。
image_size = (gray.shape[1], gray.shape[0])
rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    object_points, image_points, image_size, None, None
)

np.set_printoptions(precision=6, suppress=True)
print("内参矩阵：\n", camera_matrix)
print("畸变系数（k1, k2, p1, p2, k3）：\n", dist_coeffs.ravel())
print(f"RMS 重投影误差：{rms:.6f} 像素")

np.savez(
    "results/camera_params.npz",
    camera_matrix=camera_matrix,
    dist_coeffs=dist_coeffs,
    image_size=image_size,
    rms=rms,
)

# 用 left12 展示去畸变效果，左边是原图，右边是处理后的图。
img = cv2.imread("data/calibration/left12.jpg")
undistorted = cv2.undistort(img, camera_matrix, dist_coeffs)
cv2.imwrite("results/undistorted_left12.png", undistorted)

comparison = np.hstack((img, undistorted))
cv2.imwrite("results/undistort_comparison.png", comparison)
print("标定参数和去畸变对比图已保存到 results 文件夹。")
