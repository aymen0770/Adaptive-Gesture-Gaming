
"""
recorder.py
-----------
Sequence recording controller for Adaptive Gesture-Based Gaming.

Camera and MediaPipe ownership remain with HandCollector.

Collector interface:
    data = collector.get_frame()

    data["features"]       -> (126,) or None
    data["hand_detected"]  -> bool
    data["timestamp_ms"]   -> frame timestamp in milliseconds
    data["frame_id"]       -> frame identifier
"""

from __future__ import annotations

import time
import uuid

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


# ============================================================
# Configuration
# ============================================================

DEFAULT_SEQUENCE_LENGTH = 30
DEFAULT_FEATURE_DIM = 126
DEFAULT_COUNTDOWN_SECONDS = 3.0


# ============================================================
# Recorder State
# ============================================================

class RecorderState(Enum):
    IDLE = "idle"
    COUNTDOWN = "countdown"
    RECORDING = "recording"


# ============================================================
# Sequence Sample
# ============================================================

@dataclass
class SequenceSample:

    sequence_id: str

    features: np.ndarray

    hand_mask: np.ndarray

    timestamps_ms: np.ndarray

    frame_ids: np.ndarray

    start_time_ms: float

    end_time_ms: float

    expected_frames: int

    valid_frames: int

    metadata: dict = field(default_factory=dict)

    @property
    def frame_count(self) -> int:
        return len(self.features)

    @property
    def completeness(self) -> float:
        if self.expected_frames == 0:
            return 0.0

        return self.frame_count / self.expected_frames

    @property
    def hand_detection_rate(self) -> float:
        if self.frame_count == 0:
            return 0.0

        return self.valid_frames / self.frame_count

    @property
    def is_complete(self) -> bool:
        return self.frame_count == self.expected_frames


# ============================================================
# Recorder
# ============================================================

class Recorder:

    def __init__(
        self,
        sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
        feature_dim: int = DEFAULT_FEATURE_DIM,
        countdown_seconds: float = DEFAULT_COUNTDOWN_SECONDS,
    ):

        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")

        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive.")

        if countdown_seconds < 0:
            raise ValueError("countdown_seconds cannot be negative.")

        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.countdown_seconds = countdown_seconds

        self.state = RecorderState.IDLE

        self.countdown_start: Optional[float] = None

        self._features = []
        self._hand_mask = []
        self._timestamps_ms = []
        self._frame_ids = []

        self._completed_sequences = []

    # --------------------------------------------------------
    # Properties
    # --------------------------------------------------------

    @property
    def is_recording(self):
        return self.state == RecorderState.RECORDING

    @property
    def is_counting_down(self):
        return self.state == RecorderState.COUNTDOWN

    @property
    def current_frame_count(self):
        return len(self._features)

    @property
    def remaining_frames(self):
        return max(
            0,
            self.sequence_length - self.current_frame_count
        )

    @property
    def countdown_remaining(self):

        if not self.is_counting_down:
            return 0.0

        elapsed = time.monotonic() - self.countdown_start

        return max(
            0.0,
            self.countdown_seconds - elapsed
        )

    # --------------------------------------------------------
    # Start
    # --------------------------------------------------------

    def start(self):

        if self.state != RecorderState.IDLE:
            return False

        self._reset_buffers()

        self.countdown_start = time.monotonic()

        self.state = RecorderState.COUNTDOWN

        if self.countdown_seconds == 0:
            self._begin_recording()

        return True

    # --------------------------------------------------------
    # Begin recording
    # --------------------------------------------------------

    def _begin_recording(self):

        self.state = RecorderState.RECORDING

        self.countdown_start = None

    # --------------------------------------------------------
    # Update from HandCollector
    # --------------------------------------------------------

    def update(
        self,
        features=None,
        hand_present=None,
        timestamp_ms=None,
        frame_id=None,
    ):
        """
        Process one successfully retrieved camera frame.

        Important:
        Do not call this method when Collector.get_frame()
        returns None. That indicates camera read failure,
        not a missing hand.

        Missing hand:
            features=None
            hand_present=False

        Detected hand:
            features=(126,)
            hand_present=True
        """

        if self.state == RecorderState.IDLE:
            return None

        # Countdown uses system monotonic clock.
        if self.is_counting_down:

            elapsed = time.monotonic() - self.countdown_start

            if elapsed < self.countdown_seconds:
                return None

            self._begin_recording()

        if not self.is_recording:
            return None

        # Infer detection status if not explicitly supplied.
        if hand_present is None:
            hand_present = features is not None

        hand_present = bool(hand_present)

        # Validate timestamp.
        if timestamp_ms is None:
            timestamp_ms = time.monotonic_ns() / 1_000_000

        timestamp_ms = float(timestamp_ms)

        if not np.isfinite(timestamp_ms):
            raise ValueError("Invalid frame timestamp.")

        # Preserve chronological order.
        if self._timestamps_ms:

            if timestamp_ms <= self._timestamps_ms[-1]:
                raise ValueError(
                    "Frame timestamps must be strictly increasing."
                )

        # Validate and store features.
        if hand_present:

            if features is None:
                raise ValueError(
                    "Hand detected but features are None."
                )

            feature_array = np.asarray(
                features,
                dtype=np.float32
            )

            if feature_array.shape != (self.feature_dim,):
                raise ValueError(
                    f"Expected ({self.feature_dim},), "
                    f"received {feature_array.shape}."
                )

            if not np.all(np.isfinite(feature_array)):
                raise ValueError(
                    "Features contain NaN or Inf."
                )

            stored_features = feature_array.copy()

        else:

            stored_features = np.zeros(
                self.feature_dim,
                dtype=np.float32
            )

        # Store exactly one slot per camera frame.
        self._features.append(stored_features)

        self._hand_mask.append(hand_present)

        self._timestamps_ms.append(timestamp_ms)

        self._frame_ids.append(
            -1 if frame_id is None else int(frame_id)
        )

        # Automatic completion.
        if self.current_frame_count >= self.sequence_length:
            return self._finalize_sequence()

        return None

    # --------------------------------------------------------
    # Manual stop
    # --------------------------------------------------------

    def stop(self):

        if self.state == RecorderState.COUNTDOWN:
            self.cancel()
            return None

        if not self.is_recording:
            return None

        if not self._features:
            self.cancel()
            return None

        return self._finalize_sequence()

    # --------------------------------------------------------
    # Cancel
    # --------------------------------------------------------

    def cancel(self):

        if self.state == RecorderState.IDLE:
            return False

        self._reset_buffers()

        self.state = RecorderState.IDLE

        self.countdown_start = None

        return True

    # --------------------------------------------------------
    # Finalize
    # --------------------------------------------------------

    def _finalize_sequence(self):

        if not self._features:
            raise RuntimeError("Cannot finalize empty sequence.")

        features_array = np.stack(
            self._features
        ).astype(np.float32)

        mask_array = np.asarray(
            self._hand_mask,
            dtype=np.bool_
        )

        timestamps_array = np.asarray(
            self._timestamps_ms,
            dtype=np.float64
        )

        frame_ids_array = np.asarray(
            self._frame_ids,
            dtype=np.int64
        )

        sample = SequenceSample(

            sequence_id=str(uuid.uuid4()),

            features=features_array,

            hand_mask=mask_array,

            timestamps_ms=timestamps_array,

            frame_ids=frame_ids_array,

            start_time_ms=float(timestamps_array[0]),

            end_time_ms=float(timestamps_array[-1]),

            expected_frames=self.sequence_length,

            valid_frames=int(np.sum(mask_array)),

            metadata={
                "feature_dim": self.feature_dim,
                "sequence_length": self.sequence_length,
                "recording_type": (
                    "complete"
                    if len(features_array) == self.sequence_length
                    else "partial"
                ),
            },
        )

        self._completed_sequences.append(sample)

        self._reset_buffers()

        self.state = RecorderState.IDLE

        self.countdown_start = None

        return sample

    # --------------------------------------------------------
    # Completed sequence access
    # --------------------------------------------------------

    def get_completed_sequences(self):

        return list(self._completed_sequences)

    def pop_completed(self):

        sequences = list(self._completed_sequences)

        self._completed_sequences.clear()

        return sequences

    def clear_completed(self):

        self._completed_sequences.clear()

    # --------------------------------------------------------
    # Reset buffers
    # --------------------------------------------------------

    def _reset_buffers(self):

        self._features = []

        self._hand_mask = []

        self._timestamps_ms = []

        self._frame_ids = []
