
"""
Data Manager

Responsible for validating, labeling, saving, and loading
recorded hand gesture sequences.

Storage format:
    - NPZ: Numerical sequence arrays.
    - JSON: Labels and sequence metadata.
"""

import json
import math
import os
import re
import tempfile

from pathlib import Path

import numpy as np

from .recorder import SequenceSample
from .gesture_config import (
    GESTURE_CLASSES,
    GESTURE_TO_LABEL,
    LABEL_TO_GESTURE,
    is_valid_gesture,
)


class DataManager:
    """Manage the raw hand gesture dataset."""

    SCHEMA_VERSION = 1
    FEATURE_DIM = 126

    def __init__(self, dataset_dir="data/raw"):
        self.dataset_dir = Path(dataset_dir)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

        # Create one directory per predefined gesture.
        for gesture in GESTURE_CLASSES:
            (self.dataset_dir / gesture).mkdir(
                parents=True,
                exist_ok=True,
            )

    # ========================================================
    # Sequence ID Validation
    # ========================================================

    @staticmethod
    def _validate_sequence_id(sequence_id):
        if not isinstance(sequence_id, str):
            raise ValueError("sequence_id must be a string.")

        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]*",
            sequence_id,
        ):
            raise ValueError(
                f"Invalid sequence_id: {sequence_id!r}"
            )

    # ========================================================
    # Sequence Validation
    # ========================================================

    def validate_sequence(self, sequence):
        """
        Validate a SequenceSample before saving or using it.

        Raises:
            TypeError: Invalid sequence object or array types.
            ValueError: Invalid dimensions or inconsistent data.
        """

        if not isinstance(sequence, SequenceSample):
            raise TypeError(
                "sequence must be a SequenceSample instance."
            )

        self._validate_sequence_id(sequence.sequence_id)

        if not isinstance(sequence.metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        # Validate numerical configuration.
        for name, value in (
            ("expected_frames", sequence.expected_frames),
            ("valid_frames", sequence.valid_frames),
        ):
            if (
                not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_))
            ):
                raise TypeError(f"{name} must be an integer.")

        if sequence.expected_frames <= 0:
            raise ValueError("expected_frames must be positive.")

        if sequence.valid_frames < 0:
            raise ValueError("valid_frames cannot be negative.")

        # Convert arrays for validation without modifying
        # the original SequenceSample.
        features = np.asarray(sequence.features)
        hand_mask = np.asarray(sequence.hand_mask)
        timestamps = np.asarray(sequence.timestamps_ms)
        frame_ids = np.asarray(sequence.frame_ids)

        # Features validation.
        if features.ndim != 2:
            raise ValueError("features must be a 2D array.")

        if features.shape[1] != self.FEATURE_DIM:
            raise ValueError(
                f"Expected {self.FEATURE_DIM} features per frame, "
                f"got {features.shape[1]}."
            )

        frame_count = len(features)

        if frame_count == 0:
            raise ValueError("Sequence cannot be empty.")

        if frame_count > sequence.expected_frames:
            raise ValueError(
                "frame_count exceeds expected_frames."
            )

        if not np.issubdtype(features.dtype, np.number):
            raise TypeError("features must contain numerical values.")

        if not np.isfinite(features).all():
            raise ValueError("features contain NaN or infinity.")

        # Hand mask validation.
        if hand_mask.ndim != 1:
            raise ValueError("hand_mask must be 1D.")

        if len(hand_mask) != frame_count:
            raise ValueError(
                "hand_mask length does not match features."
            )

        if hand_mask.dtype != np.dtype(bool):
            raise TypeError("hand_mask must have boolean dtype.")

        if int(np.count_nonzero(hand_mask)) != sequence.valid_frames:
            raise ValueError(
                "valid_frames does not match hand_mask."
            )

        # Timestamp validation.
        if timestamps.ndim != 1 or len(timestamps) != frame_count:
            raise ValueError(
                "timestamps_ms must be 1D and match frame_count."
            )

        if not np.issubdtype(timestamps.dtype, np.number):
            raise TypeError("timestamps_ms must be numerical.")

        if not np.isfinite(timestamps).all():
            raise ValueError("timestamps_ms contain invalid values.")

        if np.any(np.diff(timestamps) <= 0):
            raise ValueError(
                "timestamps_ms must be strictly increasing."
            )

        # Frame ID validation.
        if frame_ids.ndim != 1 or len(frame_ids) != frame_count:
            raise ValueError(
                "frame_ids must be 1D and match frame_count."
            )

        if not np.issubdtype(frame_ids.dtype, np.integer):
            raise TypeError("frame_ids must contain integers.")

        if np.any(frame_ids < 0):
            raise ValueError("frame_ids cannot be negative.")

        if np.any(np.diff(frame_ids) <= 0):
            raise ValueError(
                "frame_ids must be strictly increasing."
            )

        # Recording time validation.
        for name, value in (
            ("start_time_ms", sequence.start_time_ms),
            ("end_time_ms", sequence.end_time_ms),
        ):
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be numerical.")

            if not isinstance(value, (int, float, np.number)):
                raise TypeError(f"{name} must be numerical.")

            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")

        if sequence.end_time_ms < sequence.start_time_ms:
            raise ValueError(
                "end_time_ms cannot be earlier than start_time_ms."
            )

        return True

    # ========================================================
    # JSON Serialization
    # ========================================================

    @staticmethod
    def _json_serializer(value):
        """Convert supported NumPy values into JSON values."""

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, Path):
            return str(value)

        raise TypeError(
            f"Object of type {type(value).__name__} "
            "is not JSON serializable."
        )

    # ========================================================
    # Storage Helpers
    # ========================================================

    @staticmethod
    def _write_json_atomic(path, data):
        """Write JSON using a temporary file."""

        temp_path = None

        try:
            fd, temp_name = tempfile.mkstemp(
                dir=path.parent,
                prefix=".tmp_",
                suffix=".json",
            )
            temp_path = Path(temp_name)

            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(
                    data,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                    default=DataManager._json_serializer,
                )

            os.replace(temp_path, path)

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def _write_npz_atomic(path, arrays):
        """Write NPZ using a temporary file."""

        temp_path = None

        try:
            fd, temp_name = tempfile.mkstemp(
                dir=path.parent,
                prefix=".tmp_",
                suffix=".npz",
            )
            temp_path = Path(temp_name)

            with os.fdopen(fd, "wb") as file:
                np.savez_compressed(file, **arrays)

            os.replace(temp_path, path)

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    # ========================================================
    # Duplicate Detection
    # ========================================================

    def _sequence_exists(self, sequence_id):
        for metadata_path in self.dataset_dir.glob("*/sequence_*.json"):
            try:
                with metadata_path.open(
                    "r",
                    encoding="utf-8",
                ) as file:
                    metadata = json.load(file)

                if metadata.get("sequence_id") == sequence_id:
                    return True

            except (OSError, json.JSONDecodeError):
                continue

        return False

    # ========================================================
    # Save Sequence
    # ========================================================

    def save_sequence(self, sequence, gesture):
        """
        Validate and save a SequenceSample.

        Returns:
            dict: Paths and labeling information.

        Raises:
            ValueError: Invalid gesture, sequence, or duplicate ID.
        """

        self.validate_sequence(sequence)

        if not is_valid_gesture(gesture):
            raise ValueError(
                f"Unknown gesture: {gesture!r}"
            )

        if self._sequence_exists(sequence.sequence_id):
            raise ValueError(
                f"Duplicate sequence_id: {sequence.sequence_id}"
            )

        gesture_label = GESTURE_TO_LABEL[gesture]

        gesture_dir = self.dataset_dir / gesture

        # Prefix filenames to make their purpose explicit.
        npz_path = gesture_dir / (
            f"sequence_{sequence.sequence_id}.npz"
        )

        json_path = gesture_dir / (
            f"sequence_{sequence.sequence_id}.json"
        )

        if npz_path.exists() or json_path.exists():
            raise ValueError(
                f"Sequence files already exist: {sequence.sequence_id}"
            )

        arrays = {
            "features": np.asarray(sequence.features),
            "hand_mask": np.asarray(sequence.hand_mask),
            "timestamps_ms": np.asarray(sequence.timestamps_ms),
            "frame_ids": np.asarray(sequence.frame_ids),
        }

        metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "sequence_id": sequence.sequence_id,
            "gesture": gesture,
            "gesture_label": gesture_label,
            "start_time_ms": float(sequence.start_time_ms),
            "end_time_ms": float(sequence.end_time_ms),
            "expected_frames": int(sequence.expected_frames),
            "valid_frames": int(sequence.valid_frames),
            "frame_count": sequence.frame_count,
            "completeness": sequence.completeness,
            "hand_detection_rate": sequence.hand_detection_rate,
            "is_complete": sequence.is_complete,
            "metadata": sequence.metadata,
            "npz_file": npz_path.name,
        }

        # Write numerical data first, then its metadata.
        self._write_npz_atomic(npz_path, arrays)

        try:
            self._write_json_atomic(json_path, metadata)

        except Exception:
            # Avoid leaving an NPZ without its metadata.
            if npz_path.exists():
                npz_path.unlink()
            raise

        return {
            "sequence_id": sequence.sequence_id,
            "gesture": gesture,
            "gesture_label": gesture_label,
            "npz_path": str(npz_path),
            "json_path": str(json_path),
        }

    # ========================================================
    # Load Sequence
    # ========================================================

    def _load_from_paths(self, npz_path, json_path):
        """Load and validate one stored sequence."""

        with json_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        if metadata.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("Unsupported dataset schema version.")

        sequence_id = metadata.get("sequence_id")
        self._validate_sequence_id(sequence_id)

        gesture = metadata.get("gesture")

        if not is_valid_gesture(gesture):
            raise ValueError("Stored gesture label is invalid.")

        expected_label = GESTURE_TO_LABEL[gesture]

        if metadata.get("gesture_label") != expected_label:
            raise ValueError("Stored gesture name and label disagree.")

        if metadata.get("npz_file") != npz_path.name:
            raise ValueError("NPZ filename does not match metadata.")

        with np.load(npz_path, allow_pickle=False) as data:
            required_keys = {
                "features",
                "hand_mask",
                "timestamps_ms",
                "frame_ids",
            }

            if set(data.files) != required_keys:
                raise ValueError("NPZ contains missing or unexpected arrays.")

            features = data["features"]
            hand_mask = data["hand_mask"]
            timestamps = data["timestamps_ms"]
            frame_ids = data["frame_ids"]

        sequence = SequenceSample(
            sequence_id=sequence_id,
            features=features,
            hand_mask=hand_mask,
            timestamps_ms=timestamps,
            frame_ids=frame_ids,
            start_time_ms=metadata["start_time_ms"],
            end_time_ms=metadata["end_time_ms"],
            expected_frames=metadata["expected_frames"],
            valid_frames=metadata["valid_frames"],
            metadata=metadata.get("metadata", {}),
        )

        self.validate_sequence(sequence)

        return {
            "sequence": sequence,
            "gesture": gesture,
            "gesture_label": expected_label,
        }

    def load_sequence(self, sequence_id, gesture):
        """Load a specific sequence using its ID and gesture."""

        self._validate_sequence_id(sequence_id)

        if not is_valid_gesture(gesture):
            raise ValueError(f"Unknown gesture: {gesture!r}")

        gesture_dir = self.dataset_dir / gesture

        npz_path = gesture_dir / f"sequence_{sequence_id}.npz"
        json_path = gesture_dir / f"sequence_{sequence_id}.json"

        if not npz_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(
                f"Sequence not found: {sequence_id}"
            )

        result = self._load_from_paths(npz_path, json_path)

        if result["sequence"].sequence_id != sequence_id:
            raise ValueError("Stored sequence ID does not match request.")

        return result

    # ========================================================
    # Load All Sequences
    # ========================================================

    def load_all_sequences(self):
        """
        Load all stored sequences.

        Returns:
            list[dict]: Each item contains sequence, gesture,
                        and gesture_label.
        """

        results = []

        for gesture in GESTURE_CLASSES:
            gesture_dir = self.dataset_dir / gesture

            for json_path in sorted(
                gesture_dir.glob("sequence_*.json")
            ):
                sequence_id = json_path.stem[len("sequence_"):]

                npz_path = gesture_dir / (
                    f"sequence_{sequence_id}.npz"
                )

                if not npz_path.is_file():
                    raise FileNotFoundError(
                        f"Missing NPZ file for {sequence_id}"
                    )

                result = self._load_from_paths(
                    npz_path,
                    json_path,
                )

                if result["gesture"] != gesture:
                    raise ValueError(
                        "Stored gesture does not match its directory."
                    )

                results.append(result)

        return results

    # ========================================================
    # Dataset Statistics
    # ========================================================

    def get_dataset_stats(self):
        """Return basic statistics for the stored dataset."""

        stats = {
            "total_sequences": 0,
            "total_frames": 0,
            "complete_sequences": 0,
            "incomplete_sequences": 0,
            "gesture_counts": {
                gesture: 0
                for gesture in GESTURE_CLASSES
            },
        }

        sequences = self.load_all_sequences()

        for item in sequences:
            sequence = item["sequence"]
            gesture = item["gesture"]

            stats["total_sequences"] += 1
            stats["total_frames"] += sequence.frame_count
            stats["gesture_counts"][gesture] += 1

            if sequence.is_complete:
                stats["complete_sequences"] += 1
            else:
                stats["incomplete_sequences"] += 1

        return stats
