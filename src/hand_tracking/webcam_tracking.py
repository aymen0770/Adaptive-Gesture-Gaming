
import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT_DIR / "models" / "mediapipe" / "hand_landmarker.task"
)

OUTPUT_DIR = ROOT_DIR / "dataset" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "hand_landmarks.csv"

CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_HANDS = 2

# ==========================================
# 2. MEDIAPIPE CONFIGURATION
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=MAX_HANDS,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================================
# 3. HAND CONNECTIONS
# ==========================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# ==========================================
# 4. CSV HEADER
# ==========================================

metadata_columns = [
    "frame_id",
    "timestamp_ms",
    "hand_index",
    "handedness",
    "handedness_score"
]

image_columns = [
    f"image_{axis}_{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

world_columns = [
    f"world_{axis}_{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

CSV_COLUMNS = (
    metadata_columns +
    image_columns +
    world_columns
)

# ==========================================
# 5. DRAW HAND LANDMARKS
# ==========================================

def draw_hand(frame, landmarks):

    height, width, _ = frame.shape

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Draw connections
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw landmarks
    for point in points:

        cv2.circle(
            frame,
            point,
            5,
            (0, 0, 255),
            -1
        )

    # Highlight wrist
    cv2.circle(
        frame,
        points[0],
        8,
        (255, 0, 0),
        -1
    )


# ==========================================
# 6. EXTRACT 21 LANDMARKS
# ==========================================

def extract_landmarks(landmarks):

    features = []

    for landmark in landmarks:

        features.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    return features


# ==========================================
# 7. CREATE CSV ROW
# ==========================================

def create_csv_row(
    frame_id,
    timestamp_ms,
    hand_index,
    handedness,
    handedness_score,
    image_landmarks,
    world_landmarks
):

    row = {
        "frame_id": frame_id,
        "timestamp_ms": timestamp_ms,
        "hand_index": hand_index,
        "handedness": handedness,
        "handedness_score": handedness_score
    }

    image_features = extract_landmarks(
        image_landmarks
    )

    world_features = extract_landmarks(
        world_landmarks
    )

    for i, value in enumerate(image_features):
        row[image_columns[i]] = value

    for i, value in enumerate(world_features):
        row[world_columns[i]] = value

    return row


# ==========================================
# 8. MAIN APPLICATION
# ==========================================

def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {MODEL_PATH}"
        )

    camera = cv2.VideoCapture(
        CAMERA_ID,
        cv2.CAP_MSMF
    )

    if not camera.isOpened():
        raise RuntimeError(
            "Cannot open webcam. Check camera permissions."
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    camera.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )

    print("Webcam started successfully.")
    print("Press Q to quit.")

    frame_id = 0
    previous_timestamp = -1
    fps = 0.0
    previous_time = time.perf_counter()

    # Open CSV file
    with open(
        CSV_PATH,
        mode="w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_COLUMNS
        )

        writer.writeheader()

        # Create MediaPipe Hand Landmarker
        with HandLandmarker.create_from_options(
            options
        ) as landmarker:

            try:

                while True:

                    success, frame = camera.read()

                    if not success:
                        print("Failed to read webcam frame.")
                        break

                    frame_id += 1

                    # Mirror image for natural interaction
                    frame = cv2.flip(frame, 1)

                    # BGR -> RGB
                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    # Create MediaPipe image
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame
                    )

                    # Monotonic timestamp in milliseconds
                    timestamp_ms = max(
                        previous_timestamp + 1,
                        int(time.perf_counter() * 1000)
                    )

                    previous_timestamp = timestamp_ms

                    # Run hand detection
                    result = landmarker.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )

                    # Process detected hands
                    for hand_index, hand_landmarks in enumerate(
                        result.hand_landmarks
                    ):

                        world_landmarks = (
                            result.hand_world_landmarks[hand_index]
                        )

                        handedness_info = (
                            result.handedness[hand_index][0]
                        )

                        handedness = (
                            handedness_info.category_name
                        )

                        handedness_score = (
                            handedness_info.score
                        )

                        # Draw landmarks
                        draw_hand(
                            frame,
                            hand_landmarks
                        )

                        # Create CSV row
                        row = create_csv_row(
                            frame_id,
                            timestamp_ms,
                            hand_index,
                            handedness,
                            handedness_score,
                            hand_landmarks,
                            world_landmarks
                        )

                        writer.writerow(row)

                    # Calculate FPS
                    current_time = time.perf_counter()

                    delta = current_time - previous_time

                    if delta > 0:
                        current_fps = 1.0 / delta

                        fps = (
                            0.9 * fps +
                            0.1 * current_fps
                        )

                    previous_time = current_time

                    # Display information
                    cv2.putText(
                        frame,
                        f"FPS: {fps:.1f}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Hands: {len(result.hand_landmarks)}",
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

                    # Flush periodically to preserve collected data
                    if frame_id % 30 == 0:
                        csv_file.flush()

                    # Exit
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            finally:

                camera.release()
                cv2.destroyAllWindows()

    print("\nTracking completed.")
    print(f"CSV saved to: {CSV_PATH}")


# ==========================================
# 9. ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
