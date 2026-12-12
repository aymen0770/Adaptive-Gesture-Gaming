
import time
from src.hand_tracking.tracker import HandTracker


def main():
    tracker = HandTracker()

    timestamps = []
    frame_ids = []

    try:
        tracker.start()

        print("Live timestamp test started.")
        print("Collecting 300 frames...")

        while len(timestamps) < 300:
            data = tracker.get_frame()

            if data is None:
                print("Camera read failed.")
                continue

            timestamps.append(data["timestamp_ms"])
            frame_ids.append(data["frame_id"])

        differences = [
            timestamps[i] - timestamps[i - 1]
            for i in range(1, len(timestamps))
        ]

        print("\n===== TIMESTAMP TEST RESULTS =====")
        print(f"Frames collected: {len(timestamps)}")
        print(f"First timestamp: {timestamps[0]}")
        print(f"Last timestamp: {timestamps[-1]}")
        print(f"Minimum interval: {min(differences)} ms")
        print(f"Maximum interval: {max(differences)} ms")
        print(f"Average interval: {sum(differences) / len(differences):.3f} ms")
        print(f"Duplicate timestamps: {len(timestamps) - len(set(timestamps))}")
        print(f"Strictly increasing: {all(d > 0 for d in differences)}")
        sequential_ids = all(
            frame_ids[i] == frame_ids[i - 1] + 1
            for i in range(1, len(frame_ids))
        )

        print(f"Sequential frame IDs: {sequential_ids}")

    finally:
        tracker.release()


if __name__ == "__main__":
    main()
