
import numpy as np
import pytest

from src.data_collection.recorder import (
    Recorder,
    RecorderState,
)


# Simulated camera interval: approximately 30 FPS.
FRAME_INTERVAL_MS = 1000.0 / 30.0


def test_normal_recording():

    recorder = Recorder(
        sequence_length=30,
        feature_dim=126,
        countdown_seconds=0
    )

    assert recorder.start()

    assert recorder.state == RecorderState.RECORDING

    completed = None

    for i in range(30):

        features = np.random.rand(126).astype(np.float32)

        result = recorder.update(
            features=features,
            hand_present=True,
            timestamp_ms=i * FRAME_INTERVAL_MS,
            frame_id=i
        )

        if result is not None:
            completed = result

    assert completed is not None

    assert completed.features.shape == (30, 126)

    assert completed.hand_mask.shape == (30,)

    assert completed.timestamps_ms.shape == (30,)

    assert completed.frame_ids.shape == (30,)

    assert completed.valid_frames == 30

    assert completed.is_complete

    assert completed.completeness == 1.0

    assert np.all(np.diff(completed.timestamps_ms) > 0)

    assert recorder.state == RecorderState.IDLE

    print("PASS: Normal recording")


def test_missing_hand():

    recorder = Recorder(
        sequence_length=30,
        countdown_seconds=0
    )

    recorder.start()

    completed = None

    for i in range(30):

        if 10 <= i < 15:

            features = None
            hand_present = False

        else:

            features = np.random.rand(126).astype(np.float32)
            hand_present = True

        result = recorder.update(
            features=features,
            hand_present=hand_present,
            timestamp_ms=i * FRAME_INTERVAL_MS,
            frame_id=i
        )

        if result is not None:
            completed = result

    assert completed is not None

    assert completed.valid_frames == 25

    assert completed.frame_count == 30

    assert np.sum(~completed.hand_mask) == 5

    assert completed.features.shape == (30, 126)

    # Missing-hand frames must contain zeros.
    assert np.all(
        completed.features[10:15] == 0
    )

    # Valid frames must remain in their original positions.
    assert np.all(completed.hand_mask[:10])

    assert np.all(completed.hand_mask[15:])

    print("PASS: Missing hand handling")


def test_manual_stop():

    recorder = Recorder(
        sequence_length=30,
        countdown_seconds=0
    )

    recorder.start()

    for i in range(12):

        recorder.update(
            features=np.random.rand(126).astype(np.float32),
            timestamp_ms=i * FRAME_INTERVAL_MS,
            frame_id=i
        )

    completed = recorder.stop()

    assert completed is not None

    assert completed.frame_count == 12

    assert completed.features.shape == (12, 126)

    assert completed.valid_frames == 12

    assert not completed.is_complete

    assert completed.metadata["recording_type"] == "partial"

    assert recorder.state == RecorderState.IDLE

    print("PASS: Manual stop")


def test_completed_queue():

    recorder = Recorder(
        sequence_length=30,
        countdown_seconds=0
    )

    recorder.start()

    for i in range(30):

        recorder.update(
            features=np.random.rand(126).astype(np.float32),
            timestamp_ms=i * FRAME_INTERVAL_MS,
            frame_id=i
        )

    # Read without removing.
    sequences = recorder.get_completed_sequences()

    assert len(sequences) == 1

    assert len(recorder.get_completed_sequences()) == 1

    # Pop and clear.
    popped = recorder.pop_completed()

    assert len(popped) == 1

    assert len(recorder.get_completed_sequences()) == 0

    print("PASS: Completed sequence queue")


def test_timestamp_validation():

    recorder = Recorder(
        sequence_length=30,
        countdown_seconds=0
    )

    recorder.start()

    recorder.update(
        features=np.random.rand(126),
        timestamp_ms=100.0,
        frame_id=0
    )

    # Duplicate timestamp must be rejected.
    with pytest.raises(ValueError):

        recorder.update(
            features=np.random.rand(126),
            timestamp_ms=100.0,
            frame_id=1
        )

    print("PASS: Timestamp validation")


def test_cancel():

    recorder = Recorder(
        sequence_length=30,
        countdown_seconds=0
    )

    recorder.start()

    recorder.update(
        features=np.random.rand(126),
        timestamp_ms=100.0,
        frame_id=0
    )

    assert recorder.cancel()

    assert recorder.state == RecorderState.IDLE

    assert recorder.current_frame_count == 0

    print("PASS: Recording cancellation")


if __name__ == "__main__":

    test_normal_recording()

    test_missing_hand()

    test_manual_stop()

    test_completed_queue()

    test_timestamp_validation()

    test_cancel()

    print("\nAll Recorder tests passed!")
