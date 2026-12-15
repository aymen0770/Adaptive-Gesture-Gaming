"""Hand Tracker: reusable webcam + MediaPipe Hand Landmarker component

Usage:
    with HandTracker() as tracker:
        data = tracker.get_frame()

"""

import time
from pathlib import Path

import cv2
import mediapipe as mp

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "mediapipe" / "hand_landmarker.task" # l path ta3 l model li ghadi ykhdm bih l tracker

# quality hd 1280x720
CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_HANDS = 2

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

HAND_CONNECTIONS = [ # les points li kaynin f l yed wl connections ta3hom
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17),
]


# ==========================================
# Helpers
# ==========================================

def draw_hand(frame, landmarks): # t7awal l i7dathiyat ta3 mediapipe ml (1,0) ll pixle w trsm les landmarks
    """Draw the 21 landmarks and their connections on a BGR frame."""
    height, width, _ = frame.shape
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)

    for point in points:
        cv2.circle(frame, point, 5, (0, 0, 255), -1)

    cv2.circle(frame, points[0], 8, (255, 0, 0), -1)  # wrist


def extract_landmarks(landmarks): # trj3 list ta3 [x,y,z, x,y,z, ...] l 21 points (63 values)
    """Return [x, y, z] for each of the 21 landmarks (63 values)."""
    return [v for lm in landmarks for v in (lm.x, lm.y, lm.z)]


def extract_hand_features(image_landmarks, world_landmarks): # trj3 list ta3 126 value (63 image + 63 world)
    """63 image values followed by 63 world values (126 total)."""
    return extract_landmarks(image_landmarks) + extract_landmarks(world_landmarks)


# ==========================================
# HandTracker
# ==========================================

class HandTracker:
    """
    Webcam + MediaPipe tracker

    get_frame() trj3 None ila ma9dretch ta9ra frame men l camera sinon trj3 dictionnaire fih:
    - frame
    - timestamp: wa9t taswir l frame
    - frame_id: ra9m ta3 l frame 
    - FPS
    - detected hands: l yedine li iktachfhom l model
    
    Webcam + MediaPipe tracker

    get_frame() returns None if the camera frame cannot be read; otherwise a
    dict with the frame, timestamp, frame id, FPS and the detected hands.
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
        flip_frame=True,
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

    def start(self): # Yetaaked beli lmodel valide w y7el l webcam w yinitializi MediaPipe
        """Validate the model, open the webcam and initialize MediaPipe."""
        if self.is_running:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {self.model_path}"
            )

        self.camera = cv2.VideoCapture(self.camera_id, self.camera_backend)

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            raise RuntimeError(
                "Cannot open webcam. Check camera permissions or camera ID."
            )

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

        try:
            self.landmarker = HandLandmarker.create_from_options(options)
        except Exception:
            self.camera.release()
            self.camera = None
            raise

        self.frame_id = 0
        self.previous_timestamp = -1
        self.previous_time = time.perf_counter()
        self.fps = 0.0
        self.is_running = True

    def get_frame(self): # Y9ra w ytraiti frame wa7da men l camera Ila ma9darch y9raha yerja3 None
        """Read and process one frame (None if the camera read fails)."""
        if not self.is_running:
            raise RuntimeError("HandTracker is not running. Call start() first.")

        success, frame = self.camera.read()
        if not success:
            return None

        self.frame_id += 1

        if self.flip_frame:
            frame = cv2.flip(frame, 1)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )

        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(
            self.previous_timestamp + 1,
            int(time.perf_counter() * 1000),
        )
        self.previous_timestamp = timestamp_ms

        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        hands = []
        for index, image_landmarks in enumerate(result.hand_landmarks):
            world_landmarks = result.hand_world_landmarks[index]
            handedness = result.handedness[index][0]

            hands.append({
                "hand_index": index,
                "handedness": handedness.category_name,
                "handedness_score": float(handedness.score),
                "image_landmarks": image_landmarks,
                "world_landmarks": world_landmarks,
                "image_features": extract_landmarks(image_landmarks),
                "world_features": extract_landmarks(world_landmarks),
                "features": extract_hand_features(
                    image_landmarks, world_landmarks
                ),
            })

        # Smoothed FPS.
        now = time.perf_counter()
        delta = now - self.previous_time
        if delta > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / delta)
        self.previous_time = now

        return {
            "frame": frame,
            "frame_id": self.frame_id,
            "timestamp_ms": timestamp_ms,
            "fps": self.fps,
            "hands": hands,
            "hand_count": len(hands),
        }

    def draw_hands(self, frame, hands): # yrsm l yedine li iktachfhom l model f l frame 
        """Draw detected hands on the frame (optional preview helper)."""
        for hand in hands:
            draw_hand(frame, hand["image_landmarks"])
        return frame

    def release(self): # ydir release l webcam w l MediaPipe resources
        """Release webcam and MediaPipe resources."""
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
# Standalone preview
# ==========================================

def main():
    with HandTracker() as tracker:
        print("Webcam started. Press Q to quit.")

        while True:
            data = tracker.get_frame()
            if data is None:
                print("Failed to read webcam frame")
                break

            frame = data["frame"]
            tracker.draw_hands(frame, data["hands"])

            lines = (
                (f"FPS: {data['fps']:.1f}", (0, 255, 0)),
                (f"Hands: {data['hand_count']}", (255, 255, 0)),
                ("Press Q to quit", (255, 255, 255)),
            )
            for i, (text, color) in enumerate(lines):
                cv2.putText(
                    frame, text, (20, 40 + 40 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
                )

            cv2.imshow("Adaptive Gesture Gaming - Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
