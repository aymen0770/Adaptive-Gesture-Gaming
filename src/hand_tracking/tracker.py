import cv2
import mediapipe as mp
# import numpy as np  # Retained from the original file; currently not required.
# import csv  # Retained from the original file; CSV writing now belongs to recorder/data_manager.
import time
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION -- CONFIGURATION TA3 PROJECT
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[2]  # path ta3 project

MODEL_PATH = (
    ROOT_DIR / "models" / "mediapipe" / "hand_landmarker.task"
)  # path ta3 model li baghi tdetecti bih lyad

# The following output configuration is retained from the original file.
# The Tracker does not save files; data_manager.py will own output paths.
# OUTPUT_DIR = ROOT_DIR / "dataset" / "raw"
# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# CSV_PATH = OUTPUT_DIR / "hand_landmarks.csv"

CAMERA_ID = 0  # id ta3 camera li baghi tdetecti biha
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_HANDS = 2  # ch7al mn yad li baghi tdetecta

# ==========================================
# 2. MEDIAPIPE CONFIGURATION -- CONFIGURATION TA3 MEDIAPIPE
# ==========================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)
RunningMode = mp.tasks.vision.RunningMode

# Keep the original MediaPipe settings as the default configuration.
options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,  # bach tdetecti lyad f video
    num_hands=MAX_HANDS,
    min_hand_detection_confidence=0.5,  # hadi bach tdetecti lyad b confidence mliha
    min_hand_presence_confidence=0.5,  # hadi bach tdetecti lyad b confidence mliha
    min_tracking_confidence=0.5  # hadi bach ttracki lyad b confidence mliha
)  # configuration ta3 mediapipe

# ==========================================
# 3. HAND CONNECTIONS -- NI9AT TA3 LYAAD LI GHADI NRBTOHOM B KHAT
# ==========================================

HAND_CONNECTIONS = [  # hadi bach y connectez les points ta3 lyad b khat yrbthom
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky finger
    (0, 17)
]

# ==========================================
# 4. CSV HEADER -- RETAINED FOR THE ORIGINAL CSV FORMAT
# ==========================================
# These columns are not used by HandTracker itself. They are retained because
# the original CSV format may still be useful in recorder/data_manager.

metadata_columns = [
    "frame_id",  # id ta3 frame
    "timestamp_ms",  # timestamp ta3 frame f milliseconds
    "hand_index",  # index ta3 lyad li tdetectat
    "handedness",  # yad li tdetectat asq yad limna wla lisra
    "handedness_score"  # confidence score ta3 yad li tdetectat asq yad limna wla lisra
]

image_columns = [
    f"image_{axis}_{i}"  # image coordinates ta3 landmarks
    for i in range(21)
    for axis in ["x", "y", "z"]
]

world_columns = [
    f"world_{axis}_{i}"  # world coordinates ta3 landmarks
    for i in range(21)
    for axis in ["x", "y", "z"]
]

CSV_COLUMNS = (
    metadata_columns +
    image_columns +
    world_columns
)  # original CSV: 5 + 63 + 63 = 131 columns

# ==========================================
# 5. DRAW HAND LANDMARKS -- NERSMO LYAD FL FRAME
# ==========================================

def draw_hand(frame, landmarks):
    """Draw the 21 hand landmarks and their connections on a frame."""

    height, width, _ = frame.shape  # ndo ltol w 3ard ta3 l frame wntjahlo channel count

    points = []

    for landmark in landmarks:  # MediaPipe coordinates are normalized between 0 and 1
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))  # pixel coordinates (x, y)

    # Draw the hand connections.
    for start, end in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),  # green, OpenCV uses BGR
            2
        )

    # Draw the landmarks.
    for point in points:
        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),  # red
            -1
        )

    # Draw the wrist landmark with a larger circle.
    cv2.circle(
        frame,
        points[0],
        8,
        (255, 0, 0),  # blue
        -1
    )


# ==========================================
# 6. EXTRACT 21 LANDMARKS -- NEXTRACTI LES LANDMARKS TA3 LYAD LI TDETECTAT F FRAME
# ==========================================

def extract_landmarks(landmarks):
    """Return x, y, z for each of the 21 landmarks (63 values)."""

    features = []

    for landmark in landmarks:
        features.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])  # collect all landmark coordinates in one list

    return features


def extract_hand_features(image_landmarks, world_landmarks):
    """Return the combined image + world features for one hand (126 values).

    Order: 63 image-coordinate values followed by 63 world-coordinate values.
    """
    return extract_landmarks(image_landmarks) + extract_landmarks(world_landmarks)


# ==========================================
# 7. CREATE CSV ROW -- RETAINED FOR COMPATIBILITY WITH THE ORIGINAL CSV FORMAT
# ==========================================
# This helper is retained. The Tracker does not write CSV files; that task
# will be handled by the data collection layer.

def create_csv_row(
    frame_id,
    timestamp_ms,
    hand_index,
    handedness,
    handedness_score,
    image_landmarks,
    world_landmarks
):
    """Create one row using the original 131-column CSV structure."""

    row = {
        "frame_id": frame_id,
        "timestamp_ms": timestamp_ms,
        "hand_index": hand_index,
        "handedness": handedness,
        "handedness_score": handedness_score
    }

    image_features = extract_landmarks(image_landmarks)
    world_features = extract_landmarks(world_landmarks)

    for i, value in enumerate(image_features):
        row[image_columns[i]] = value

    for i, value in enumerate(world_features):
        row[world_columns[i]] = value

    return row


# ==========================================
# 8. HAND TRACKER CLASS -- REUSABLE TRACKING COMPONENT
# ==========================================

class HandTracker:
    """Reusable webcam + MediaPipe tracker.

    Usage:
        tracker = HandTracker()
        tracker.start()
        frame_data = tracker.get_frame()
        tracker.release()

    get_frame() returns None if the webcam frame cannot be read. Otherwise it
    returns a dictionary containing the frame, timestamp, frame counter, FPS,
    and a list of detected hands. Each hand contains 126 combined features.
    """

    def __init__(
        self,
        camera_id=CAMERA_ID,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
        max_hands=MAX_HANDS,
        model_path=MODEL_PATH,
        camera_backend=cv2.CAP_MSMF,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        flip_frame=True
    ):
        self.camera_id = camera_id
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.max_hands = max_hands
        self.model_path = Path(model_path)
        self.camera_backend = camera_backend
        self.flip_frame = flip_frame

        self.min_hand_detection_confidence = min_hand_detection_confidence
        self.min_hand_presence_confidence = min_hand_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self.camera = None
        self.landmarker = None
        self.frame_id = 0
        self.previous_timestamp = -1
        self.previous_time = None
        self.fps = 0.0
        self.is_running = False

    def start(self):
        """Validate the model, open the webcam, and initialize MediaPipe."""
        if self.is_running:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {self.model_path}"
            )

        self.camera = cv2.VideoCapture(
            self.camera_id,
            self.camera_backend
        )

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            raise RuntimeError(
                "Cannot open webcam. Check camera permissions or camera ID."
            )

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        tracker_options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )

        try:
            self.landmarker = HandLandmarker.create_from_options(
                tracker_options
            )
        except Exception:
            self.camera.release()
            self.camera = None
            raise

        self.frame_id = 0
        self.previous_timestamp = -1
        self.previous_time = time.perf_counter()
        self.fps = 0.0
        self.is_running = True

    def get_frame(self):
        """Read and process one frame.

        Returns None when no frame can be read. No CSV writing or GUI display
        takes place here; the caller (for example collector.py) controls those.
        """
        if not self.is_running:
            raise RuntimeError("HandTracker is not running. Call start() first.")

        success, frame = self.camera.read()
        if not success:
            return None

        self.frame_id += 1

        # Flip the image horizontally so the webcam preview feels natural.
        if self.flip_frame:
            frame = cv2.flip(frame, 1)

        # OpenCV BGR -> MediaPipe RGB.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Monotonic timestamp in milliseconds; VIDEO mode requires increasing timestamps.
        timestamp_ms = max(
            self.previous_timestamp + 1,
            int(time.perf_counter() * 1000)
        )
        self.previous_timestamp = timestamp_ms

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        detected_hands = []

        for hand_index, hand_landmarks in enumerate(result.hand_landmarks):
            world_landmarks = result.hand_world_landmarks[hand_index]
            handedness_info = result.handedness[hand_index][0]

            hand_data = {
                "hand_index": hand_index,
                "handedness": handedness_info.category_name,
                "handedness_score": float(handedness_info.score),
                "image_landmarks": hand_landmarks,
                "world_landmarks": world_landmarks,
                "image_features": extract_landmarks(hand_landmarks),
                "world_features": extract_landmarks(world_landmarks),
                "features": extract_hand_features(
                    hand_landmarks,
                    world_landmarks
                )
            }
            detected_hands.append(hand_data)

        # FPS calculation retained from the original implementation.
        current_time = time.perf_counter()
        delta = current_time - self.previous_time

        if delta > 0:
            current_fps = 1.0 / delta
            self.fps = 0.9 * self.fps + 0.1 * current_fps

        self.previous_time = current_time

        return {
            "frame": frame,
            "frame_id": self.frame_id,
            "timestamp_ms": timestamp_ms,
            "fps": self.fps,
            "hands": detected_hands,
            "hand_count": len(detected_hands)
        }

    def draw_hands(self, frame, hands):
        """Draw detected hands on the supplied frame (optional preview helper)."""
        for hand in hands:
            draw_hand(frame, hand["image_landmarks"])
        return frame

    def release(self):
        """Release webcam and MediaPipe resources safely."""
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        self.is_running = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


# ==========================================
# 9. MAIN APPLICATION -- SIMPLE TRACKER TEST
# ==========================================
# This small main() is only a standalone test/preview. The actual data
# collection GUI will call HandTracker directly from collector.py.

def main():
    tracker = HandTracker()

    try:
        tracker.start()
        print("Webcam started successfully")
        print("Press Q to quit")

        while True:
            frame_data = tracker.get_frame()

            if frame_data is None:
                print("Failed to read webcam frame")
                break

            frame = frame_data["frame"]
            hands = frame_data["hands"]

            tracker.draw_hands(frame, hands)

            cv2.putText(
                frame,
                f"FPS: {frame_data['fps']:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Hands: {frame_data['hand_count']}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Press Q to quit",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Adaptive Gesture Gaming - Hand Tracking",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        tracker.release()
        cv2.destroyAllWindows()

    print("\nTracking completed")


# ==========================================
# 10. ORIGINAL MAIN APPLICATION -- PRESERVED AS COMMENTS
# ==========================================
# The complete original main application is retained below, line by line,
# as comments. The active standalone preview above now uses HandTracker.
# CSV recording will be implemented in the data collection layer.

# # ==========================================
# # 8. MAIN APPLICATION
# # ==========================================
#
# def main():
#
#     if not MODEL_PATH.exists(): # nchof ida model ta3 mediapipe kayn f path, ila ma kaynch nrodo exception 
#         raise FileNotFoundError(
#             f"MediaPipe model not found: {MODEL_PATH}"
#         )
#
#     camera = cv2.VideoCapture(
#         CAMERA_ID, 
#         cv2.CAP_MSMF # hadi bach ncha3lo webcam f windows b Microsoft Media Foundation, ila ma knch n9dro nst3mlo cv2.CAP_DSHOW
#     ) # ncha3lo webcam 
#
#     if not camera.isOpened(): # nchof ida webcam cha3lat, ila ma cha3latch nrodo exception
#         raise RuntimeError(
#             "Cannot open webcam check camera permissions"
#         )
#
#     camera.set(
#         cv2.CAP_PROP_FRAME_WIDTH,
#         FRAME_WIDTH
#     ) # n7ot width ta3 frame rana dayrin 1280p
#
#     camera.set(
#         cv2.CAP_PROP_FRAME_HEIGHT,
#         FRAME_HEIGHT
#     ) # n7ot height ta3 frame rana dayrin 720p
#
#     camera.set(
#         cv2.CAP_PROP_BUFFERSIZE,
#         1
#     ) # n7ot buffer size ta3 webcam bach n9dro n9raw frame wa7da f wa9t
#
#     print("Webcam started successfully")
#     print("Press Q to quit")
#
#     frame_id = 0 # n7to counter bach n3rfou ch7al mn frame tdetectat
#     previous_timestamp = -1 # n7to variable bach n7sbo timestamp ta3 frame li tdetectat f milliseconds
#     fps = 0.0 # n7to variable bach n7sbo fps ta3 webcam
#     previous_time = time.perf_counter() # n7to variable bach n7sbo fps ta3 webcam
#
#     # n7alo csv file bach n7oto fih les landmarks ta3 lyad fl frame
#     with open(
#         CSV_PATH, # path ta3 csv file li baghi n7oto fih les landmarks
#         mode="w", # w bach n7alo csv file f mode ta3 write
#         newline="", 
#         encoding="utf-8" 
#     ) as csv_file:
#
#         writer = csv.DictWriter(
#             csv_file,
#             fieldnames=CSV_COLUMNS
#         ) # hadi bach n7alo csv file f mode ta3 write w n7to fih les landmarks ta3 lyad li tdetectat f frame
#
#         writer.writeheader() # hada l star lwl ta3 csv file li nktbo fih les columns ta3 les landmarks
#
#         # n7alo mediapipe hand landmarker bach ndetectiw lyad f frame
#         with HandLandmarker.create_from_options(
#             options
#         ) as landmarker:
#
#             try:
#
#                 while True:
#
#                     success, frame = camera.read() # n9ro frame mn webcam
#
#                     if not success:
#                         print("Failed to read webcam frame")
#                         break
#
#                     frame_id += 1 # nzido counter bach n3rfou ch7al mn frame tdetectat
#
#                     # n9lbo l image horizontal bach tban natural f webcam
#                     frame = cv2.flip(frame, 1) 
#
#                     # BGR -> RGB (OpenCV tkhdm b BGR w mediapipe tkhdm b RGB)
#                     rgb_frame = cv2.cvtColor(
#                         frame,
#                         cv2.COLOR_BGR2RGB
#                     )
#
#                     # ncreayo mediapipe image object 
#                     mp_image = mp.Image(
#                         image_format=mp.ImageFormat.SRGB, # mediapipe tkhdm b RGB
#                         data=rgb_frame # data ta3 frame 
#                     )
#
#                     # Monotonic timestamp in milliseconds
#                     timestamp_ms = max(
#                         previous_timestamp + 1, 
#                         int(time.perf_counter() * 1000) # ml seconds ll milliseconds
#                     ) # n7sbo timestamp ta3 frame b milliseconds 
#
#                     previous_timestamp = timestamp_ms # n7to timestamp ta3 frame f variable bach n7sbo timestamp ta3 frame li moraha
#
#                     # ncha3lo l hand detection 
#                     result = landmarker.detect_for_video(
#                         mp_image, # l image
#                         timestamp_ms # timestamp ta3 image b milliseconds
#                     )
#
#                     # nprocessiw les hands li tdetectaw f frame
#                     for hand_index, hand_landmarks in enumerate(
#                         result.hand_landmarks # احداثيات ta3 l yad fl image
#                     ):
#
#                         world_landmarks = (
#                             result.hand_world_landmarks[hand_index]
#                         )
#
#                         handedness_info = (
#                             result.handedness[hand_index][0]
#                         )
#
#                         handedness = (
#                             handedness_info.category_name
#                         )
#
#                         handedness_score = (
#                             handedness_info.score
#                         )
#
#                         # nersmo ni9at lyad f frame
#                         draw_hand(
#                             frame,
#                             hand_landmarks
#                         )
#
#                         # ncreayo row fi csv
#                         row = create_csv_row(
#                             frame_id,
#                             timestamp_ms,
#                             hand_index,
#                             handedness,
#                             handedness_score,
#                             hand_landmarks,
#                             world_landmarks
#                         )
#
#                         writer.writerow(row)
#
#                     # n7asbo FPS
#                     current_time = time.perf_counter()
#
#                     delta = current_time - previous_time
#
#                     if delta > 0:
#                         current_fps = 1.0 / delta
#
#                         fps = (
#                             0.9 * fps +
#                             0.1 * current_fps
#                         )
#
#                     previous_time = current_time
#
#                     # Display l information fl ecran
#                     cv2.putText(
#                         frame, # frame li baghi nktbo fih l information
#                         f"FPS: {fps:.1f}", # l information li baghi nktbo
#                         (20, 40), # position ta3 l information fl frame
#                         cv2.FONT_HERSHEY_SIMPLEX, # font li baghi nst3mlo bach nktbo l information
#                         1, # size ta3 l information
#                         (0, 255, 0), # color ta3 l information (green) OpenCV tkhdm bl BGR format
#                         2 # thickness ta3 l information
#                     )
#
#                     cv2.putText(
#                         frame,
#                         f"Hands: {len(result.hand_landmarks)}",
#                         (20, 80),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.8,
#                         (255, 255, 0),
#                         2
#                     )
#
#                     cv2.putText(
#                         frame,
#                         "Press Q to quit",
#                         (20, 120),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.7,
#                         (255, 255, 255),
#                         2
#                     )
#
#                     cv2.imshow(
#                         "Adaptive Gesture Gaming - Hand Tracking",
#                         frame
#                     )
#
#                     # bach nsaveiw les data li tcollectaw f csv file
#                     if frame_id % 30 == 0:
#                         csv_file.flush()
#
#                     # tquiti l program b Q
#                     if cv2.waitKey(1) & 0xFF == ord("q"):
#                         break
#
#             finally:
#
#                 camera.release() # n7abso l webcam
#                 cv2.destroyAllWindows() # n7abso l windows li t7alo
#
#     print("\nTracking completed")
#     print(f"CSV saved to: {CSV_PATH}")
#
#
# # ==========================================
# # 9.NOQTA TA3 L BDAYA
# # ==========================================
#
# if __name__ == "__main__": 
#     main()

# ==========================================
# 11. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
