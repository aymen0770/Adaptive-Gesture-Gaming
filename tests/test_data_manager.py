
"""
Tests for DataManager.

Run:
    pytest tests/test_data_manager.py -v
"""

import json

import numpy as np
import pytest

from src.data_collection.recorder import SequenceSample
from src.data_collection.data_manager import DataManager


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def manager(tmp_path):
    return DataManager(dataset_dir=tmp_path / "dataset")


def make_sequence(
    sequence_id="test_001",
    frame_count=30,
    expected_frames=30,
    valid_frames=None,
    metadata=None,
):
    if valid_frames is None:
        valid_frames = frame_count

    hand_mask = np.zeros(frame_count, dtype=bool)
    hand_mask[:valid_frames] = True

    return SequenceSample(
        sequence_id=sequence_id,
        features=np.random.default_rng(42).random(
            (frame_count, 126)
        ).astype(np.float32),
        hand_mask=hand_mask,
        timestamps_ms=np.arange(
            frame_count, dtype=np.int64
        ) * 33 + 1000,
        frame_ids=np.arange(
            frame_count, dtype=np.int64
        ),
        start_time_ms=1000.0,
        end_time_ms=1000.0 + (frame_count - 1) * 33,
        expected_frames=expected_frames,
        valid_frames=valid_frames,
        metadata=metadata or {},
    )


# ============================================================
# Initialization Tests
# ============================================================

def test_manager_creates_gesture_directories(tmp_path):
    manager = DataManager(tmp_path / "dataset")

    from src.data_collection.gesture_config import GESTURE_CLASSES

    for gesture in GESTURE_CLASSES:
        assert (manager.dataset_dir / gesture).is_dir()


# ============================================================
# Validation Tests
# ============================================================

def test_valid_sequence(manager):
    sequence = make_sequence()

    assert manager.validate_sequence(sequence) is True


def test_invalid_sequence_type(manager):
    with pytest.raises(TypeError):
        manager.validate_sequence({})


def test_invalid_feature_dimensions(manager):
    sequence = make_sequence()
    sequence.features = np.zeros((30, 63), dtype=np.float32)

    with pytest.raises(ValueError, match="126"):
        manager.validate_sequence(sequence)


def test_invalid_hand_mask_length(manager):
    sequence = make_sequence()
    sequence.hand_mask = np.ones(29, dtype=bool)

    with pytest.raises(ValueError, match="hand_mask"):
        manager.validate_sequence(sequence)


def test_invalid_hand_mask_dtype(manager):
    sequence = make_sequence()
    sequence.hand_mask = np.ones(30, dtype=np.int64)

    with pytest.raises(TypeError, match="boolean"):
        manager.validate_sequence(sequence)


def test_invalid_valid_frames_count(manager):
    sequence = make_sequence()
    sequence.valid_frames = 20

    with pytest.raises(ValueError, match="valid_frames"):
        manager.validate_sequence(sequence)


def test_non_finite_features(manager):
    sequence = make_sequence()
    sequence.features[0, 0] = np.nan

    with pytest.raises(ValueError, match="NaN or infinity"):
        manager.validate_sequence(sequence)


def test_non_finite_timestamps(manager):
    sequence = make_sequence()

    sequence.timestamps_ms = sequence.timestamps_ms.astype(np.float64)
    sequence.timestamps_ms[5] = np.inf

    with pytest.raises(ValueError):
        manager.validate_sequence(sequence)


def test_non_increasing_timestamps(manager):
    sequence = make_sequence()
    sequence.timestamps_ms[5] = sequence.timestamps_ms[4]

    with pytest.raises(ValueError, match="strictly increasing"):
        manager.validate_sequence(sequence)


def test_non_increasing_frame_ids(manager):
    sequence = make_sequence()
    sequence.frame_ids[5] = sequence.frame_ids[4]

    with pytest.raises(ValueError, match="strictly increasing"):
        manager.validate_sequence(sequence)


def test_invalid_sequence_id(manager):
    sequence = make_sequence(sequence_id="../invalid")

    with pytest.raises(ValueError, match="sequence_id"):
        manager.validate_sequence(sequence)


# ============================================================
# Save and Load Tests
# ============================================================

def test_save_and_load_sequence(manager):
    sequence = make_sequence()

    manager.save_sequence(sequence, "Open_Palm")

    loaded = manager.load_sequence(
        "test_001",
        "Open_Palm",
    )

    restored = loaded["sequence"]

    assert loaded["gesture"] == "Open_Palm"
    assert loaded["gesture_label"] == 0

    assert restored.sequence_id == sequence.sequence_id

    assert np.array_equal(
        restored.features,
        sequence.features,
    )

    assert np.array_equal(
        restored.hand_mask,
        sequence.hand_mask,
    )

    assert np.array_equal(
        restored.timestamps_ms,
        sequence.timestamps_ms,
    )

    assert np.array_equal(
        restored.frame_ids,
        sequence.frame_ids,
    )


def test_saved_json_metadata(manager):
    sequence = make_sequence(
        metadata={"subject": "test_subject"}
    )

    result = manager.save_sequence(
        sequence,
        "Open_Palm",
    )

    with open(result["json_path"], "r", encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["gesture"] == "Open_Palm"
    assert metadata["gesture_label"] == 0
    assert metadata["sequence_id"] == "test_001"
    assert metadata["schema_version"] == 1
    assert metadata["metadata"]["subject"] == "test_subject"


def test_invalid_gesture_rejected(manager):
    sequence = make_sequence()

    with pytest.raises(ValueError, match="Unknown gesture"):
        manager.save_sequence(sequence, "Unknown")


def test_duplicate_sequence_id_rejected(manager):
    sequence = make_sequence()

    manager.save_sequence(sequence, "Open_Palm")

    with pytest.raises(ValueError, match="Duplicate"):
        manager.save_sequence(sequence, "Open_Palm")


def test_duplicate_id_across_gestures_rejected(manager):
    sequence = make_sequence()

    manager.save_sequence(sequence, "Open_Palm")

    with pytest.raises(ValueError, match="Duplicate"):
        manager.save_sequence(sequence, "Fist")


def test_missing_sequence_raises_error(manager):
    with pytest.raises(FileNotFoundError):
        manager.load_sequence(
            "missing_001",
            "Open_Palm",
        )


# ============================================================
# Incomplete Sequence Tests
# ============================================================

def test_incomplete_sequence_preserved(manager):
    sequence = make_sequence(
        sequence_id="incomplete_001",
        frame_count=18,
        expected_frames=30,
        valid_frames=12,
    )

    manager.save_sequence(sequence, "Fist")

    loaded = manager.load_sequence(
        "incomplete_001",
        "Fist",
    )

    restored = loaded["sequence"]

    assert restored.frame_count == 18
    assert restored.expected_frames == 30
    assert restored.valid_frames == 12

    assert restored.completeness == pytest.approx(0.6)

    assert restored.hand_detection_rate == pytest.approx(
        12 / 18
    )

    assert restored.is_complete is False


def test_missing_hand_frames_preserved(manager):
    sequence = make_sequence(
        sequence_id="missing_hand_001",
        frame_count=30,
        expected_frames=30,
        valid_frames=20,
    )

    manager.save_sequence(sequence, "Fist")

    loaded = manager.load_sequence(
        "missing_hand_001",
        "Fist",
    )

    restored = loaded["sequence"]

    assert np.count_nonzero(restored.hand_mask) == 20
    assert np.count_nonzero(~restored.hand_mask) == 10


# ============================================================
# Dataset Loading Tests
# ============================================================

def test_load_all_sequences(manager):
    first = make_sequence("sequence_001")
    second = make_sequence("sequence_002")

    manager.save_sequence(first, "Open_Palm")
    manager.save_sequence(second, "Fist")

    sequences = manager.load_all_sequences()

    assert len(sequences) == 2

    gestures = {item["gesture"] for item in sequences}

    assert gestures == {"Open_Palm", "Fist"}


def test_missing_npz_file_raises_error(manager):
    sequence = make_sequence()

    saved = manager.save_sequence(sequence, "Open_Palm")

    import os
    os.remove(saved["npz_path"])

    with pytest.raises(FileNotFoundError):
        manager.load_sequence("test_001", "Open_Palm")


def test_corrupted_json_raises_error(manager):
    sequence = make_sequence()

    saved = manager.save_sequence(sequence, "Open_Palm")

    with open(saved["json_path"], "w", encoding="utf-8") as file:
        file.write("{ invalid json")

    with pytest.raises(json.JSONDecodeError):
        manager.load_sequence("test_001", "Open_Palm")


# ============================================================
# Statistics Tests
# ============================================================

def test_dataset_statistics(manager):
    manager.save_sequence(
        make_sequence("open_001"),
        "Open_Palm",
    )

    manager.save_sequence(
        make_sequence("open_002"),
        "Open_Palm",
    )

    manager.save_sequence(
        make_sequence(
            sequence_id="fist_001",
            frame_count=18,
            expected_frames=30,
            valid_frames=12,
        ),
        "Fist",
    )

    stats = manager.get_dataset_stats()

    assert stats["total_sequences"] == 3
    assert stats["total_frames"] == 78

    assert stats["complete_sequences"] == 2
    assert stats["incomplete_sequences"] == 1

    assert stats["gesture_counts"]["Open_Palm"] == 2
    assert stats["gesture_counts"]["Fist"] == 1


# ============================================================
# Storage Failure Tests
# ============================================================

def test_npz_removed_if_json_saving_fails(
    manager,
    monkeypatch,
):
    sequence = make_sequence()

    def failing_json_writer(path, data):
        raise OSError("Simulated JSON storage failure")

    monkeypatch.setattr(
        manager,
        "_write_json_atomic",
        failing_json_writer,
    )

    with pytest.raises(OSError):
        manager.save_sequence(sequence, "Open_Palm")

    gesture_dir = manager.dataset_dir / "Open_Palm"

    assert not (
        gesture_dir / "sequence_test_001.npz"
    ).exists()

    assert not (
        gesture_dir / "sequence_test_001.json"
    ).exists()
