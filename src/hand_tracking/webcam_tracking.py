
import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION -- CONFIGURATION TA3 PROJECT
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[2] # path ta3 project

MODEL_PATH = (
    ROOT_DIR / "models" / "mediapipe" / "hand_landmarker.task"
) # path ta3 model li baghi tdetecti bih lyad

OUTPUT_DIR = ROOT_DIR / "dataset" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "hand_landmarks.csv" # path ta3 csv li baghi tsavi fih les landmarks

CAMERA_ID = 0 # id ta3 camera li baghi tdetecti biha
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MAX_HANDS = 2 # ch7al mn yad li baghi tdetecta

# ==========================================
# 2. MEDIAPIPE CONFIGURATION -- CONFIGURATION TA3 MEDIAPIPE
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
    running_mode=RunningMode.VIDEO, # bach tdetecti lyad f video
    num_hands=MAX_HANDS,
    min_hand_detection_confidence=0.5, # hadi bach tdetecti lyad b confidence mliha
    min_hand_presence_confidence=0.5, # hadi bach tdetecti lyad b confidence mliha
    min_tracking_confidence=0.5 # hadi bach ttracki lyad b confidence mliha
) # configuration ta3 mediapipe 

# ==========================================
# 3. HAND CONNECTIONS -- NI9AT TA3 LYAAD LI GHADI NRBTOHOM B KHAT
# ==========================================

HAND_CONNECTIONS = [ # hadi bach y connectez les points ta3 lyad b khat yrbthom
    (0, 1), (1, 2), (2, 3), (3, 4), # Thumb 
    (0, 5), (5, 6), (6, 7), (7, 8), # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12), # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky finger
    (0, 17) 
]

# ==========================================
# 4. CSV HEADER -- CONFIGURATION TA3 CSV
# ==========================================

metadata_columns = [
    "frame_id", # id ta3 frame
    "timestamp_ms", # timestamp ta3 frame f milliseconds
    "hand_index", # index ta3 lyad li tdetectat
    "handedness", # yad li tdetectat asq yad limna wla lisra
    "handedness_score" # confidence score ta3 yad li tdetectat asq yad limna wla lisra
]

image_columns = [
    f"image_{axis}_{i}" # image coordinates ta3 landmarks
    for i in range(21)
    for axis in ["x", "y", "z"]
]

world_columns = [
    f"world_{axis}_{i}" # world coordinates ta3 landmarks
    for i in range(21) 
    for axis in ["x", "y", "z"] 
] 

CSV_COLUMNS = (
    metadata_columns +
    image_columns +
    world_columns
) # ghadi njam3o les columns fi csv file 5 + 63 + 63 = 131 columns
# ghadi tji hak :
# frame_id, timestamp_ms, hand_index, handedness, handedness_score,
# image_x_0, image_y_0, image_z_0, ..., image_z_20,
# world_x_0, world_y_0, world_z_0, ..., world_z_20

# ==========================================
# 5. DRAW HAND LANDMARKS -- NERSMO LYAD FL FRAME
# ==========================================

def draw_hand(frame, landmarks):

    height, width, _ = frame.shape # ndo ltol w 3ard ta3 l frame wntjahlo channel count

    points = []

    for landmark in landmarks: # mediapipe y3tik 9ima ta3 les landmarks bin 0 w 1, Open cv khash 9ima ta3 les pixels, aya ndrbo 9ima ta3 les landmarks b width w height bach nt7aslo 3la valeur ta3 les pixels

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y)) # hna n7ato pixel value ta3 les landmarks f list points tji (x, y)

    # nersmo les connections ta3 lyad b khat
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame, # frame li baghi nersmo fih
            points[start], # point ta3 badya
            points[end], # point ta3 nihaya
            (0, 255, 0), # color ta3 khat (green) OpenCV tkhdm bl BGR format
            2 # thickness ta3 khat
        )

    # nersmo les landmarks b dawira
    for point in points:

        cv2.circle(
            frame, # frame li baghi nersmo fih
            point, # point ta3 landmark
            5, # radius ta3 dawira
            (0, 0, 255), # color ta3 dawira (red) OpenCV tkhdm bl BGR format
            -1 # hadi bch fill the circle
        )

    # nersmo landmark ta3 badya (wrist) b dawira kbira 
    cv2.circle(
        frame, # frame li baghi nersmo fih
        points[0], # point ta3 wrist
        8, # radius ta3 dawira
        (255, 0, 0), # color ta3 dawira (blue) OpenCV tkhdm bl BGR format
        -1 # hadi bch fill the circle
    )


# ==========================================
# 6. EXTRACT 21 LANDMARKS -- NEXTRACTI LES LANDMARKS TA3 LYAD LI TDETECTAT F FRAME
# ==========================================

def extract_landmarks(landmarks): # textracti les landmarks ta3 lyad li tdetectat f frame w treturni list ta3 les features (x, y, z) ta3 les landmarks

    features = [] 

    for landmark in landmarks:

        features.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ]) # ndiro extend bch njam3o les features ta3 les landmarks f list wa7da

    return features


# ==========================================
# 7. CREATE CSV ROW -- NCRIYO ROW FI CSV
# ==========================================

def create_csv_row(
    frame_id,
    timestamp_ms,
    hand_index,
    handedness,
    handedness_score,
    image_landmarks,
    world_landmarks
): # hadi function li tcreayi row fi csv file li fih les features ta3 les landmarks ta3 lyad li tdetectat f frame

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

    if not MODEL_PATH.exists(): # nchof ida model ta3 mediapipe kayn f path, ila ma kaynch nrodo exception 
        raise FileNotFoundError(
            f"MediaPipe model not found: {MODEL_PATH}"
        )

    camera = cv2.VideoCapture(
        CAMERA_ID, 
        cv2.CAP_MSMF # hadi bach ncha3lo webcam f windows b Microsoft Media Foundation, ila ma knch n9dro nst3mlo cv2.CAP_DSHOW
    ) # ncha3lo webcam 

    if not camera.isOpened(): # nchof ida webcam cha3lat, ila ma cha3latch nrodo exception
        raise RuntimeError(
            "Cannot open webcam check camera permissions"
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    ) # n7ot width ta3 frame rana dayrin 1280p

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    ) # n7ot height ta3 frame rana dayrin 720p

    camera.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    ) # n7ot buffer size ta3 webcam bach n9dro n9raw frame wa7da f wa9t

    print("Webcam started successfully")
    print("Press Q to quit")

    frame_id = 0 # n7to counter bach n3rfou ch7al mn frame tdetectat
    previous_timestamp = -1 # n7to variable bach n7sbo timestamp ta3 frame li tdetectat f milliseconds
    fps = 0.0 # n7to variable bach n7sbo fps ta3 webcam
    previous_time = time.perf_counter() # n7to variable bach n7sbo fps ta3 webcam

    # n7alo csv file bach n7oto fih les landmarks ta3 lyad fl frame
    with open(
        CSV_PATH, # path ta3 csv file li baghi n7oto fih les landmarks
        mode="w", # w bach n7alo csv file f mode ta3 write
        newline="", 
        encoding="utf-8" 
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_COLUMNS
        ) # hadi bach n7alo csv file f mode ta3 write w n7to fih les landmarks ta3 lyad li tdetectat f frame

        writer.writeheader() # hada l star lwl ta3 csv file li nktbo fih les columns ta3 les landmarks

        # n7alo mediapipe hand landmarker bach ndetectiw lyad f frame
        with HandLandmarker.create_from_options(
            options
        ) as landmarker:

            try:

                while True:

                    success, frame = camera.read() # n9ro frame mn webcam

                    if not success:
                        print("Failed to read webcam frame")
                        break

                    frame_id += 1 # nzido counter bach n3rfou ch7al mn frame tdetectat

                    # n9lbo l image horizontal bach tban natural f webcam
                    frame = cv2.flip(frame, 1) 

                    # BGR -> RGB (OpenCV tkhdm b BGR w mediapipe tkhdm b RGB)
                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    # ncreayo mediapipe image object 
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB, # mediapipe tkhdm b RGB
                        data=rgb_frame # data ta3 frame 
                    )

                    # Monotonic timestamp in milliseconds
                    timestamp_ms = max(
                        previous_timestamp + 1, 
                        int(time.perf_counter() * 1000) # ml seconds ll milliseconds
                    ) # n7sbo timestamp ta3 frame b milliseconds 

                    previous_timestamp = timestamp_ms # n7to timestamp ta3 frame f variable bach n7sbo timestamp ta3 frame li moraha

                    # ncha3lo l hand detection 
                    result = landmarker.detect_for_video(
                        mp_image, # l image
                        timestamp_ms # timestamp ta3 image b milliseconds
                    )

                    # nprocessiw les hands li tdetectaw f frame
                    for hand_index, hand_landmarks in enumerate(
                        result.hand_landmarks # احداثيات ta3 l yad fl image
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

                        # nersmo ni9at lyad f frame
                        draw_hand(
                            frame,
                            hand_landmarks
                        )

                        # ncreayo row fi csv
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

                    # n7asbo FPS
                    current_time = time.perf_counter()

                    delta = current_time - previous_time

                    if delta > 0:
                        current_fps = 1.0 / delta

                        fps = (
                            0.9 * fps +
                            0.1 * current_fps
                        )

                    previous_time = current_time

                    # Display l information fl ecran
                    cv2.putText(
                        frame, # frame li baghi nktbo fih l information
                        f"FPS: {fps:.1f}", # l information li baghi nktbo
                        (20, 40), # position ta3 l information fl frame
                        cv2.FONT_HERSHEY_SIMPLEX, # font li baghi nst3mlo bach nktbo l information
                        1, # size ta3 l information
                        (0, 255, 0), # color ta3 l information (green) OpenCV tkhdm bl BGR format
                        2 # thickness ta3 l information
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

                    # bach nsaveiw les data li tcollectaw f csv file
                    if frame_id % 30 == 0:
                        csv_file.flush()

                    # tquiti l program b Q
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            finally:

                camera.release() # n7abso l webcam
                cv2.destroyAllWindows() # n7abso l windows li t7alo

    print("\nTracking completed")
    print(f"CSV saved to: {CSV_PATH}")


# ==========================================
# 9.NOQTA TA3 L BDAYA
# ==========================================

if __name__ == "__main__": 
    main()
