
import cv2

for camera_id in range(10):
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)

    if cap.isOpened():
        ret, frame = cap.read()

        if ret:
            print(f"Camera {camera_id}: WORKING")
            cv2.imshow(f"Camera {camera_id}", frame)
            cv2.waitKey(1500)
            cv2.destroyAllWindows()
        else:
            print(f"Camera {camera_id}: opened but no frame")
    else:
        print(f"Camera {camera_id}: unavailable")

    cap.release()

cv2.destroyAllWindows()
