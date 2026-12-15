"""

Data Manager:
Mas2oul 3la validation saving w loading ta3 les sequences
ينشئ dossier pour chaque gesture f data/raw/
Yverifi types w dimensions (126 features), NaN/Inf, hand_mask, timestamps w frame_ids
Y7ami les paths men attaques kif ../x w yrefusi les IDs invalides
Yconverti NumPy w Path l JSON values
Ykteb les fichiers بطريقة atomic bach mayb9ach fichier ناقص ila sra erreur
save_sequence(): yverifi sequence w gesture, ychecki duplication w ysave les donnees f NPZ w metadata f JSON
load_sequence(): ychargi sequence wa7da w yverifi les donnees
load_all_sequences(): ychargi ga3 les sequences w ychecki belli kol gesture fi dossier ta3ha
get_dataset_stats(): y7seb nombre ta3 les sequences, frames, completed/partial w nombre ta3 kol gesture
Les fichiers NPZ yethamlo bla pickle bach ykoun loading plus securisi


Data Manager: validate, label, save and load recorded gesture sequences.

Storage format (one pair of files per sequence, inside a folder per gesture):
    sequence_<id>.npz   numerical arrays
    sequence_<id>.json  label + metadata
"""

import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from .gesture_config import (
    GESTURE_CLASSES,
    GESTURE_TO_LABEL,
    is_valid_gesture,
)
from .recorder import SequenceSample

NPZ_KEYS = {"features", "hand_mask", "timestamps_ms", "frame_ids"}


def _is_int(value):
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.bool_))
    )


def _is_number(value):
    return (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, (bool, np.bool_))
    )


class DataManager:
    """Manage the raw hand gesture dataset."""

    SCHEMA_VERSION = 1
    FEATURE_DIM = 126

    def __init__(self, dataset_dir="data/raw"):
        self.dataset_dir = Path(dataset_dir)

        for gesture in GESTURE_CLASSES:
            (self.dataset_dir / gesture).mkdir(parents=True, exist_ok=True)

    # ========================================================
    # Validation
    # ========================================================

    @staticmethod
    def _validate_sequence_id(sequence_id):
        if not isinstance(sequence_id, str):
            raise ValueError("sequence_id must be a string.")

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sequence_id):
            raise ValueError(f"Invalid sequence_id: {sequence_id!r}")

    def validate_sequence(self, sequence):
        """Validate a SequenceSample (without modifying it)."""

        if not isinstance(sequence, SequenceSample):
            raise TypeError("sequence must be a SequenceSample instance.")

        self._validate_sequence_id(sequence.sequence_id)

        if not isinstance(sequence.metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        for name in ("expected_frames", "valid_frames"):
            if not _is_int(getattr(sequence, name)):
                raise TypeError(f"{name} must be an integer.")

        if sequence.expected_frames <= 0:
            raise ValueError("expected_frames must be positive.")

        if sequence.valid_frames < 0:
            raise ValueError("valid_frames cannot be negative.")

        features = np.asarray(sequence.features)
        hand_mask = np.asarray(sequence.hand_mask)
        timestamps = np.asarray(sequence.timestamps_ms)
        frame_ids = np.asarray(sequence.frame_ids)

        # Features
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
            raise ValueError("frame_count exceeds expected_frames.")

        if not np.issubdtype(features.dtype, np.number):
            raise TypeError("features must contain numerical values.")

        if not np.isfinite(features).all():
            raise ValueError("features contain NaN or infinity.")

        # Hand mask
        if hand_mask.ndim != 1:
            raise ValueError("hand_mask must be 1D.")

        if len(hand_mask) != frame_count:
            raise ValueError("hand_mask length does not match features.")

        if hand_mask.dtype != np.dtype(bool):
            raise TypeError("hand_mask must have boolean dtype.")

        if int(np.count_nonzero(hand_mask)) != sequence.valid_frames:
            raise ValueError("valid_frames does not match hand_mask.")

        # Timestamps
        if timestamps.ndim != 1 or len(timestamps) != frame_count:
            raise ValueError("timestamps_ms must be 1D and match frame_count.")

        if not np.issubdtype(timestamps.dtype, np.number):
            raise TypeError("timestamps_ms must be numerical.")

        if not np.isfinite(timestamps).all():
            raise ValueError("timestamps_ms contain invalid values.")

        if np.any(np.diff(timestamps) <= 0):
            raise ValueError("timestamps_ms must be strictly increasing.")

        # Frame IDs
        if frame_ids.ndim != 1 or len(frame_ids) != frame_count:
            raise ValueError("frame_ids must be 1D and match frame_count.")

        if not np.issubdtype(frame_ids.dtype, np.integer):
            raise TypeError("frame_ids must contain integers.")

        if np.any(frame_ids < 0):
            raise ValueError("frame_ids cannot be negative.")

        if np.any(np.diff(frame_ids) <= 0):
            raise ValueError("frame_ids must be strictly increasing.")

        # Recording times
        for name in ("start_time_ms", "end_time_ms"):
            value = getattr(sequence, name)

            if not _is_number(value):
                raise TypeError(f"{name} must be numerical.")

            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")

        if sequence.end_time_ms < sequence.start_time_ms:
            raise ValueError("end_time_ms cannot be earlier than start_time_ms.")

        return True

    # ========================================================
    # Atomic writing
    # ========================================================

    @staticmethod
    def _json_serializer(value):
        """Convert NumPy / Path values into JSON-compatible values."""
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(
            f"Object of type {type(value).__name__} is not JSON serializable."
        )

    @staticmethod
    def _write_atomic(path, mode, write_fn, **open_kwargs):
        """Write to a temp file in the same folder, then replace `path`."""
        fd, temp_name = tempfile.mkstemp(
            dir=path.parent, prefix=".tmp_", suffix=path.suffix
        )
        temp_path = Path(temp_name)

        try:
            with os.fdopen(fd, mode, **open_kwargs) as file:
                write_fn(file)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    @staticmethod
    def _write_json_atomic(path, data):
        DataManager._write_atomic(
            path,
            "w",
            lambda f: json.dump(
                data,
                f,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
                default=DataManager._json_serializer,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _write_npz_atomic(path, arrays):
        DataManager._write_atomic(
            path, "wb", lambda f: np.savez_compressed(f, **arrays)
        )

    # ========================================================
    # Save
    # ========================================================

    def _sequence_exists(self, sequence_id):
        for metadata_path in self.dataset_dir.glob("*/sequence_*.json"):
            try:
                with metadata_path.open("r", encoding="utf-8") as file:
                    if json.load(file).get("sequence_id") == sequence_id:
                        return True
            except (OSError, json.JSONDecodeError):
                continue

        return False

    def save_sequence(self, sequence, gesture):
        """Validate and save a SequenceSample. Returns paths and label info."""

        self.validate_sequence(sequence)

        if not is_valid_gesture(gesture):
            raise ValueError(f"Unknown gesture: {gesture!r}")

        if self._sequence_exists(sequence.sequence_id):
            raise ValueError(f"Duplicate sequence_id: {sequence.sequence_id}")

        label = GESTURE_TO_LABEL[gesture]
        gesture_dir = self.dataset_dir / gesture
        npz_path = gesture_dir / f"sequence_{sequence.sequence_id}.npz"
        json_path = gesture_dir / f"sequence_{sequence.sequence_id}.json"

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
            "gesture_label": label,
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

        # NPZ first, then JSON; never leave an NPZ without its metadata.
        self._write_npz_atomic(npz_path, arrays)

        try:
            self._write_json_atomic(json_path, metadata)
        except Exception:
            npz_path.unlink(missing_ok=True)
            raise

        return {
            "sequence_id": sequence.sequence_id,
            "gesture": gesture,
            "gesture_label": label,
            "npz_path": str(npz_path),
            "json_path": str(json_path),
        }

    # ========================================================
    # Load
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

        label = GESTURE_TO_LABEL[gesture]

        if metadata.get("gesture_label") != label:
            raise ValueError("Stored gesture name and label disagree.")

        if metadata.get("npz_file") != npz_path.name:
            raise ValueError("NPZ filename does not match metadata.")

        with np.load(npz_path, allow_pickle=False) as data:
            if set(data.files) != NPZ_KEYS:
                raise ValueError("NPZ contains missing or unexpected arrays.")

            arrays = {key: data[key] for key in NPZ_KEYS}

        sequence = SequenceSample(
            sequence_id=sequence_id,
            features=arrays["features"],
            hand_mask=arrays["hand_mask"],
            timestamps_ms=arrays["timestamps_ms"],
            frame_ids=arrays["frame_ids"],
            start_time_ms=metadata["start_time_ms"],
            end_time_ms=metadata["end_time_ms"],
            expected_frames=metadata["expected_frames"],
            valid_frames=metadata["valid_frames"],
            metadata=metadata.get("metadata", {}),
        )

        self.validate_sequence(sequence)

        return {"sequence": sequence, "gesture": gesture, "gesture_label": label}

    def load_sequence(self, sequence_id, gesture):
        """Load one sequence by ID and gesture."""

        self._validate_sequence_id(sequence_id)

        if not is_valid_gesture(gesture):
            raise ValueError(f"Unknown gesture: {gesture!r}")

        gesture_dir = self.dataset_dir / gesture
        npz_path = gesture_dir / f"sequence_{sequence_id}.npz"
        json_path = gesture_dir / f"sequence_{sequence_id}.json"

        if not npz_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"Sequence not found: {sequence_id}")

        result = self._load_from_paths(npz_path, json_path)

        if result["sequence"].sequence_id != sequence_id:
            raise ValueError("Stored sequence ID does not match request.")

        return result

    def load_all_sequences(self):
        """Load every stored sequence: list of {sequence, gesture, gesture_label}."""

        results = []

        for gesture in GESTURE_CLASSES:
            gesture_dir = self.dataset_dir / gesture

            for json_path in sorted(gesture_dir.glob("sequence_*.json")):
                sequence_id = json_path.stem[len("sequence_"):]
                npz_path = gesture_dir / f"sequence_{sequence_id}.npz"

                if not npz_path.is_file():
                    raise FileNotFoundError(f"Missing NPZ file for {sequence_id}")

                result = self._load_from_paths(npz_path, json_path)

                if result["gesture"] != gesture:
                    raise ValueError(
                        "Stored gesture does not match its directory."
                    )

                results.append(result)

        return results

    # ========================================================
    # Statistics
    # ========================================================

    def get_dataset_stats(self):
        stats = {
            "total_sequences": 0,
            "total_frames": 0,
            "complete_sequences": 0,
            "incomplete_sequences": 0,
            "gesture_counts": {g: 0 for g in GESTURE_CLASSES},
        }

        for item in self.load_all_sequences():
            sequence = item["sequence"]

            stats["total_sequences"] += 1
            stats["total_frames"] += sequence.frame_count
            stats["gesture_counts"][item["gesture"]] += 1

            key = "complete_sequences" if sequence.is_complete else "incomplete_sequences"
            stats[key] += 1

        return stats
