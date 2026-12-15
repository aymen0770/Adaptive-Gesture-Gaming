"""
Sequence Recorder: Composant mas2oul 3la tasjil les mouvements (Sequences) w fih:
- countdown: y3ti wa9t d attente 9bel ma yebda tasjil
- fixed-length capture: ysejjel nombre محدد men les Frames
- manual stop: n9edro n7ebso recording manuellement
- cancel: n9edro nelghiw عملية tasjil
Mouhim: La gestion ta3 la camera w MediaPipe teb9a 3la HandCollector. L Recorder ghir يستقبل les donnees ta3 kol Frame li t9rat b najah

Kol mara la camera te9ra Frame b najah, Recorder يستقبل:
- features: les donnees numeriques ta3 mouvement l yed (126 valeurs) wela None
- hand_present: asq l yed detectee wela non 
- timestamp_ms: wa9t li t9rat fih l Frame
- frame_id: numero ta3 l Frame

Mouhim bezaf: Ida la camera ma 9dretch te9ra Frame w collector raja3 None ma lazemech n3ayto ll update()

psq hadi Camera Failure machi Missing Hand

Ya3ni kayen far9:
- Missing Hand: l camera khadama bsah ma l9atch lyed
- Camera Failure: la camera ma 9dretch te9ra la tswira aslan

------------------------------------------------------------------------------------------------------------------

Sequence recorder: countdown, fixed-length capture, manual stop, cancel.

Camera and MediaPipe ownership stay with HandCollector. The Recorder only
receives one entry per successfully read camera frame:

    recorder.update(
        features=data["features"],          # (126,) or None
        hand_present=data["hand_detected"],
        timestamp_ms=data["timestamp_ms"],
        frame_id=data["frame_id"],
    )

Do NOT call update() when the camera read fails (collector returns None):
that is a camera failure, not a missing hand.
"""

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

DEFAULT_SEQUENCE_LENGTH = 30
DEFAULT_FEATURE_DIM = 126
DEFAULT_COUNTDOWN_SECONDS = 3.0


class RecorderState(Enum):
    IDLE = "idle"
    COUNTDOWN = "countdown"
    RECORDING = "recording"


@dataclass
class SequenceSample: # class li kayna fih les donnees ta3 sequence li tsajlat
    """
    features --> Matrice fiha les données ta3 les frames, ya3ni nombre ta3 les frames × 126 valeurs لكل frame
    hand_mask --> Pour chaque frame ybayen wach lyed kant detectee wela non
    timestamps_ms وframe_ids --> Y7afdo 3la timestamp w numero ta3 kol frame
    start_time_ms وend_time_ms --> Wa9t li bda fih recording w wa9t li 7bs fih
    expected_frames --> Nombre ta3 les frames li rah lazm yetsejl (30)
    valid_frames --> Nombre ta3 les frames li kanet fihom lyed detectee
    metadata --> Informations supplementaires 3la recording par exemple details w parametres إضافية
    """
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
    def frame_count(self):
        return len(self.features)

    @property
    def completeness(self):
        if self.expected_frames == 0:
            return 0.0
        return self.frame_count / self.expected_frames

    @property
    def hand_detection_rate(self):
        if self.frame_count == 0:
            return 0.0
        return self.valid_frames / self.frame_count

    @property
    def is_complete(self):
        return self.frame_count == self.expected_frames


class Recorder:
    """
    Sequence Recorder:
    Ysejjel les frames ta3 l yed b countdown wela directement
    start() tebda recording ida l recorder f IDLE
    update() tet3ayet mara par frame ناجحة w tverifi timestamp w features (126 valeurs)
    Ida l yed ma kantch detectee ykhezzen des zeros m3a hand_mask=False bach y7afed 3la timing ta3 sequence
    Ki ykemel 30 frames y7bs recording w يرجع SequenceSample
    stop() ywa9ef recording manuellement w ysejjel partial sequence
    cancel() يلغي recording w يرجع l etat l IDLE
    get_completed_sequences(), pop_completed() w clear_completed() ydirou gestion ta3 les sequences terminees
    Les fonctions internes ytakalfou b debut recording w reset ta3 buffers/state w conversion des donnees vers NumPy arrays avec UUID
"""

    def __init__(
        self,
        sequence_length=DEFAULT_SEQUENCE_LENGTH,
        feature_dim=DEFAULT_FEATURE_DIM,
        countdown_seconds=DEFAULT_COUNTDOWN_SECONDS,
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
        self.countdown_start = None
        self._completed_sequences = []
        self._reset_buffers()

    # ---------------- Properties ----------------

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
        return max(0, self.sequence_length - self.current_frame_count)

    @property
    def countdown_remaining(self):
        if not self.is_counting_down:
            return 0.0
        elapsed = time.monotonic() - self.countdown_start
        return max(0.0, self.countdown_seconds - elapsed)

    # ---------------- Control ----------------

    def start(self):
        if self.state != RecorderState.IDLE:
            return False

        self._reset_buffers()
        self.countdown_start = time.monotonic()
        self.state = RecorderState.COUNTDOWN

        if self.countdown_seconds == 0:
            self._begin_recording()

        return True

    def stop(self):
        """Stop manually; returns the (possibly partial) sample or None."""
        if self.is_counting_down:
            self.cancel()
            return None

        if not self.is_recording:
            return None

        if not self._features:
            self.cancel()
            return None

        return self._finalize_sequence()

    def cancel(self):
        if self.state == RecorderState.IDLE:
            return False

        self._reset_state()
        return True

    # ---------------- Update ----------------

    def update(self, features=None, hand_present=None,
               timestamp_ms=None, frame_id=None):
        """Process one camera frame. Returns a SequenceSample when finished."""
        if self.state == RecorderState.IDLE:
            return None

        if self.is_counting_down:
            if self.countdown_remaining > 0:
                return None
            self._begin_recording()

        if hand_present is None:
            hand_present = features is not None
        hand_present = bool(hand_present)

        if timestamp_ms is None:
            timestamp_ms = time.monotonic_ns() / 1_000_000
        timestamp_ms = float(timestamp_ms)

        if not np.isfinite(timestamp_ms):
            raise ValueError("Invalid frame timestamp.")

        if self._timestamps_ms and timestamp_ms <= self._timestamps_ms[-1]:
            raise ValueError("Frame timestamps must be strictly increasing.")

        if hand_present:
            if features is None:
                raise ValueError("Hand detected but features are None.")

            stored = np.array(features, dtype=np.float32)  # copy

            if stored.shape != (self.feature_dim,):
                raise ValueError(
                    f"Expected ({self.feature_dim},), received {stored.shape}."
                )
            if not np.all(np.isfinite(stored)):
                raise ValueError("Features contain NaN or Inf.")
        else:
            stored = np.zeros(self.feature_dim, dtype=np.float32)

        # Exactly one slot per camera frame.
        self._features.append(stored)
        self._hand_mask.append(hand_present)
        self._timestamps_ms.append(timestamp_ms)
        self._frame_ids.append(-1 if frame_id is None else int(frame_id))

        if self.current_frame_count >= self.sequence_length:
            return self._finalize_sequence()

        return None

    # ---------------- Completed sequences ----------------

    def get_completed_sequences(self):
        return list(self._completed_sequences)

    def pop_completed(self):
        sequences = list(self._completed_sequences)
        self._completed_sequences.clear()
        return sequences

    def clear_completed(self):
        self._completed_sequences.clear()

    # ---------------- Internals ----------------

    def _begin_recording(self):
        self.state = RecorderState.RECORDING
        self.countdown_start = None

    def _reset_buffers(self):
        self._features = []
        self._hand_mask = []
        self._timestamps_ms = []
        self._frame_ids = []

    def _reset_state(self):
        self._reset_buffers()
        self.state = RecorderState.IDLE
        self.countdown_start = None

    def _finalize_sequence(self):
        if not self._features:
            raise RuntimeError("Cannot finalize empty sequence.")

        features = np.stack(self._features).astype(np.float32)
        mask = np.asarray(self._hand_mask, dtype=np.bool_)
        timestamps = np.asarray(self._timestamps_ms, dtype=np.float64)
        frame_ids = np.asarray(self._frame_ids, dtype=np.int64)

        sample = SequenceSample(
            sequence_id=str(uuid.uuid4()),
            features=features,
            hand_mask=mask,
            timestamps_ms=timestamps,
            frame_ids=frame_ids,
            start_time_ms=float(timestamps[0]),
            end_time_ms=float(timestamps[-1]),
            expected_frames=self.sequence_length,
            valid_frames=int(mask.sum()),
            metadata={
                "feature_dim": self.feature_dim,
                "sequence_length": self.sequence_length,
                "recording_type": (
                    "complete" if len(features) == self.sequence_length
                    else "partial"
                ),
            },
        )

        self._completed_sequences.append(sample)
        self._reset_state()
        return sample
