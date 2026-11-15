import cv2
import numpy as np

img = cv2.imread("data/photo.jpg")

if img is None:
    print("图片读取失败，请检查路径")
else:
    print("shape：", img.shape)
    print("dtype：", img.dtype)

    height, width, channels = img.shape
    print("高度：", height)
    print("宽度：", width)
    print("通道数：", channels)
    u = width // 2
    v = height // 2

    print("坐标 (u, v)：", (u, v))
    print("BGR 值：", img[v, u])


    crop = img[120:360, 160:480]

    print("裁剪的 shape：", crop.shape)

    saved = cv2.imwrite("results/crop.jpg", crop)
    if saved:
        print("裁剪图保存成功")
    else:
        print("裁剪图保存失败")


    red_img = img.copy()

    red_img[50:150, 50:150] = [0, 0, 255]

    saved = cv2.imwrite("results/red_patch.png", red_img)
    if saved:
        print("局部改色图保存成功")
    else:
        print("局部改色图保存失败")



    blue_only = img.copy()
    blue_only[:, :, [1, 2]] = 0

    green_only = img.copy()
    green_only[:, :, [0, 2]] = 0

    red_only = img.copy()
    red_only[:, :, [0, 1]] = 0

    saved_b = cv2.imwrite("results/only_b.png", blue_only)
    saved_g = cv2.imwrite("results/only_g.png", green_only)
    saved_r = cv2.imwrite("results/only_r.png", red_only)

    print("三张通道图保存成功：", saved_b and saved_g and saved_r)


    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print("原图的 shape：", img.shape)
    print("仅 B/G/R 图的 shape：", blue_only.shape, green_only.shape, red_only.shape)
    print("灰度图的 shape：", gray.shape)
    saved = cv2.imwrite("results/gray.png", gray)
    print("灰度图保存成功：", saved)


    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    row1 = np.hstack((img, red_img, blue_only))
    row2 = np.hstack((green_only, red_only, gray_bgr))

    comparison = np.vstack((row1, row2))

    saved = cv2.imwrite("results/channels_comparison.png", comparison)
    print("六图对比保存成功：", saved)

    noisy = gray.copy()

    rng = np.random.default_rng(42)
    noise_ratio = 0.05
    noise_count = int(noisy.size * noise_ratio)

    positions = rng.choice(
        noisy.size, size=noise_count, replace=False
    )

    half = noise_count // 2
    noisy.flat[positions[:half]] = 0
    noisy.flat[positions[half:]] = 255

    saved = cv2.imwrite("results/noisy.png", noisy)
    print("选中的噪声像素数：", noise_count)
    print("含噪图保存成功：", saved)


    median3 = cv2.medianBlur(noisy, 3)
    median9 = cv2.medianBlur(noisy, 9)

    saved3 = cv2.imwrite("results/median_3.png", median3)
    saved9 = cv2.imwrite("results/median_9.png", median9)

    print("3×3 滤波图保存成功：", saved3)
    print("9×9 滤波图保存成功：", saved9)



    filter_row1 = np.hstack((gray, noisy))
    filter_row2 = np.hstack((median3, median9))

    filter_comparison = np.vstack((filter_row1, filter_row2))

    saved = cv2.imwrite(
        "results/filter_comparison.png", filter_comparison
    )
    print("滤波对比图保存成功：", saved)


    u1, u2 = 360, 520
    v1, v2 = 20, 180

    zoom_row1 = np.hstack((
        gray[v1:v2, u1:u2],
        noisy[v1:v2, u1:u2]
    ))

    zoom_row2 = np.hstack((
        median3[v1:v2, u1:u2],
        median9[v1:v2, u1:u2]
    ))

    zoom_comparison = np.vstack((zoom_row1, zoom_row2))

    zoom_comparison = cv2.resize(
        zoom_comparison,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_NEAREST
    )

    saved = cv2.imwrite("results/filter_zoom.png", zoom_comparison)
    print("局部放大对比保存成功：", saved)
