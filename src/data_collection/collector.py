"""
Hand Collector: Composant ykhdem fou9 HandTracker bach yjma3 les données ta3 l yed b tari9a منظمة
- Y3awed yesta3mel nafs HandTracker bla ma y7el camera jdida wla ينشئ instance jdida ta3 MediaPipe
- Yekhtar yed wa7da 3la 7sab handedness (yemin / ysar) wla 3la 7sab lindex
- Ila l yed ma tdetectatch yrj3 None f les valeurs ta3ha bla ma y3amar les landmarks b des zero
Important: Lenregistrement w la sauvegarde مسؤول عليهم recorder.py w data_manager.py machi Hand Collector

Hand Collector: structured hand data on top of an existing HandTracker

- Reuses one HandTracker (no second camera / MediaPipe instance)
- Selects one hand (by handedness or by index)
- Missing hand => explicit None values (no zero-filled landmarks)

Recording and saving belong to recorder.py and data_manager.py
"""

from ..hand_tracking.tracker import HandTracker

FEATURE_SIZES = (
    ("image_features", 63),
    ("world_features", 63),
    ("features", 126),
)


class HandCollector:

    def __init__(self, tracker=None, hand_index=0, handedness=None):
        """
        Les parametres:
        - tracker: ya3ni HandTracker li deja kayen w nsta3mloh (par defaut: HandTracker(max_hands=1)), bla ma ننشؤو واحد جديد
        - hand_index: lindex ta3 lyed li habin nkhtaroha (par defaut 0 ya3ni awal yed)
        - handedness: parametre ikhtiyari, n9edro n7adoo "Left" wela "Right". Had parametre 3ando priorite 3la hand_index ya3ni ila kan محدد howa li yetsta3mel f l ikhtiyar.

        Settings:
            tracker: existing HandTracker (default: HandTracker(max_hands=1))
            hand_index: index of the hand to select (default 0)
            handedness: optional "Left"/"Right"; takes priority over hand_index
        """
        if handedness is not None:
            handedness = handedness.strip().capitalize()
            if handedness not in ("Left", "Right"):
                raise ValueError("handedness must be 'Left', 'Right', or None.")

        if not isinstance(hand_index, int) or hand_index < 0:0
            raise ValueError("hand_index must be a non-negative integer.")

        self.tracker = tracker if tracker is not None else HandTracker(max_hands=1)
        self.hand_index = hand_index
        self.handedness = handedness
        self.is_running = False

    def start(self):
        if self.is_running:
            return
        self.tracker.start()
        self.is_running = True

    def _select_hand(self, hands):
        if self.handedness is not None:
            return next(
                (h for h in hands if h.get("handedness") == self.handedness),
                None,
            )

        return hands[self.hand_index] if self.hand_index < len(hands) else None

    @staticmethod
    def _validate_features(hand):
        for key, size in FEATURE_SIZES:
            values = hand.get(key)
            if values is None or len(values) != size:
                raise ValueError(f"Invalid {key}: expected {size} values.")

    def get_frame(self): # Y9ra w ytraiti frame wa7da men l camera Ila ma9darch y9raha yerja3 None
        if not self.is_running:
            raise RuntimeError("HandCollector is not running. Call start() first.")

        frame_data = self.tracker.get_frame()
        if frame_data is None:
            return None

        hands = frame_data.get("hands", [])
        hand = self._select_hand(hands)

        if hand is not None:
            self._validate_features(hand)

        def field(key):
            return hand[key] if hand is not None else None

        return {
            "frame": frame_data["frame"],
            "frame_id": frame_data["frame_id"],
            "timestamp_ms": frame_data["timestamp_ms"],
            "fps": frame_data["fps"],
            "hands": hands,
            "hand_count": len(hands),
            "hand_detected": hand is not None,
            "hand": hand,
            "features": field("features"),
            "image_features": field("image_features"),
            "world_features": field("world_features"),
            "handedness": field("handedness"),
            "handedness_score": field("handedness_score"),
        }

    def draw_hands(self, frame, hands): # yrsm l yedine li iktachfhom l model f l frame
        return self.tracker.draw_hands(frame, hands)

    def release(self): # ydir release l webcam w l MediaPipe resources
        try:
            self.tracker.release()
        finally:
            self.is_running = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
        return False
