import cv2
from pathlib import Path

Path("data").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("摄像头打开失败")
else:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头帧")
            break

        cv2.imshow('Camera Capture', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            saved = cv2.imwrite("data/photo.jpg", frame)
            if saved:
                print("照片已保存")
            else:
                print("照片保存失败")


cap.release()
cv2.destroyAllWindows()
