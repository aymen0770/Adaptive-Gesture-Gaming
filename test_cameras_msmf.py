
import cv2

for camera_id in range(5):
    print(f"\nTesting camera {camera_id}...")

    cap = cv2.VideoCapture(camera_id, cv2.CAP_MSMF)

    if not cap.isOpened():
        print("Cannot open")
        cap.release()
        continue

    ret, frame = cap.read()

    if ret:
        print(f"SUCCESS: Camera {camera_id}")
        cv2.imshow("DroidCam Test", frame)
        cv2.waitKey(3000)
        cv2.destroyAllWindows()
    else:
        print("Opened, but cannot read frame")

    cap.release()

cv2.destroyAllWindows()
