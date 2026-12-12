"""
Hand Collector
--------------
A lightweight collection layer built on top of the existing HandTracker.

Responsibilities:
- Reuse HandTracker (no second camera or MediaPipe instance).
- Retrieve frame data.
- Expose all detected hands.
- Select one hand when requested.
- Represent missing-hand frames explicitly.

Recording and dataset saving belong to recorder.py and data_manager.py.
"""

from pathlib import Path
import sys


# Support both:
#   python src/data_collection/collector.py
# and package-based imports.
if __package__ in (None, ""):
    SRC_DIR = Path(__file__).resolve().parents[1]
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    from hand_tracking.tracker import HandTracker
else:
    from ..hand_tracking.tracker import HandTracker


class HandCollector:
    """Collect structured hand-tracking data from an existing HandTracker."""

    def __init__(
        self,
        tracker=None,
        hand_index=0,
        handedness=None
    ):
        """
        Args:
            tracker:
                Existing HandTracker instance.
                If omitted, a new HandTracker(max_hands=1) is created.

            hand_index:
                Index of the hand to select from the detected hands list.
                Defaults to 0 (first detected hand).

            handedness:
                Optional preferred handedness: "Left" or "Right".
                If provided, this takes priority over hand_index.
        """
        if handedness is not None:
            handedness = handedness.strip().capitalize()

            if handedness not in ("Left", "Right"):
                raise ValueError(
                    "handedness must be 'Left', 'Right', or None."
                )

        if not isinstance(hand_index, int) or hand_index < 0:
            raise ValueError("hand_index must be a non-negative integer.")

        self.tracker = tracker if tracker is not None else HandTracker(
            max_hands=1
        )

        self.hand_index = hand_index
        self.handedness = handedness
        self.is_running = False

    def start(self):
        """Start the underlying tracker."""
        if self.is_running:
            return

        self.tracker.start()
        self.is_running = True

    def _select_hand(self, hands):
        """Select a hand without modifying the original hands list."""

        if not hands:
            return None

        if self.handedness is not None:
            for hand in hands:
                if hand.get("handedness") == self.handedness:
                    return hand

            return None

        if self.hand_index >= len(hands):
            return None

        return hands[self.hand_index]

    @staticmethod
    def _validate_features(hand):
        """Check the expected feature dimensions for a detected hand."""

        image_features = hand.get("image_features")
        world_features = hand.get("world_features")
        combined_features = hand.get("features")

        if image_features is None or len(image_features) != 63:
            raise ValueError(
                "Invalid image_features: expected 63 values."
            )

        if world_features is None or len(world_features) != 63:
            raise ValueError(
                "Invalid world_features: expected 63 values."
            )

        if combined_features is None or len(combined_features) != 126:
            raise ValueError(
                "Invalid features: expected 126 combined values."
            )

    def get_frame(self):
        """
        Retrieve and normalize one tracking frame.

        Returns:
            None:
                If the underlying camera cannot read a frame.

            dict:
                Frame metadata, all detected hands, and the selected hand.

                If no hand is detected:
                    hand_detected = False
                    hand = None
                    hands = []

                No artificial or zero-filled landmarks are generated.
        """
        if not self.is_running:
            raise RuntimeError(
                "HandCollector is not running. Call start() first."
            )

        frame_data = self.tracker.get_frame()

        # Camera/frame read failure.
        if frame_data is None:
            return None

        hands = frame_data.get("hands", [])
        selected_hand = self._select_hand(hands)

        if selected_hand is not None:
            self._validate_features(selected_hand)

        return {
            "frame": frame_data["frame"],
            "frame_id": frame_data["frame_id"],
            "timestamp_ms": frame_data["timestamp_ms"],
            "fps": frame_data["fps"],

            # All detected hands remain available.
            "hands": hands,
            "hand_count": len(hands),

            # Selected-hand information.
            "hand_detected": selected_hand is not None,
            "hand": selected_hand,

            # Convenient feature access.
            "features": (
                selected_hand["features"]
                if selected_hand is not None
                else None
            ),
            "image_features": (
                selected_hand["image_features"]
                if selected_hand is not None
                else None
            ),
            "world_features": (
                selected_hand["world_features"]
                if selected_hand is not None
                else None
            ),
            "handedness": (
                selected_hand["handedness"]
                if selected_hand is not None
                else None
            ),
            "handedness_score": (
                selected_hand["handedness_score"]
                if selected_hand is not None
                else None
            )
        }

    def draw_hands(self, frame, hands):
        """Draw detected hands using the underlying tracker helper."""
        return self.tracker.draw_hands(frame, hands)

    def release(self):
        """Release the underlying tracker resources."""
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


def main():
    """Standalone collector test with a webcam preview."""

    import cv2

    collector = HandCollector()

    try:
        collector.start()
        print("HandCollector started. Press Q to quit.")

        while True:
            data = collector.get_frame()

            if data is None:
                print("Camera frame could not be read.")
                break

            frame = data["frame"]

            collector.draw_hands(frame, data["hands"])

            if data["hand_detected"]:
                status = (
                    f"Hand: {data['handedness']} | "
                    f"Features: {len(data['features'])}"
                )
            else:
                status = "No selected hand detected"

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if data["hand_detected"] else (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"FPS: {data['fps']:.1f} | "
                f"Hands: {data['hand_count']}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.imshow("Hand Collector Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as error:
        print(f"Collector error: {error}")
        raise

    finally:
        collector.release()
        cv2.destroyAllWindows()
        print("HandCollector released.")


if __name__ == "__main__":
    main()