
"""
Gesture Configuration

Defines the fixed gesture classes used throughout
the hand gesture recognition project.
"""

from typing import Final


# Fixed gesture classes.
# The order must remain consistent across the entire project.
GESTURE_CLASSES: Final[tuple[str, ...]] = (
    "Open_Palm",
    "Fist",
    "Thumb_Up",
    "Thumb_Down",
    "Pointing_Up",
    "Victory",
    "I_Love_You",
    "Rock",
)


# Total number of gesture classes.
NUM_GESTURES: Final[int] = len(GESTURE_CLASSES)


# Mapping: gesture name -> numerical label.
GESTURE_TO_LABEL: Final[dict[str, int]] = {
    gesture: index
    for index, gesture in enumerate(GESTURE_CLASSES)
}


# Mapping: numerical label -> gesture name.
LABEL_TO_GESTURE: Final[dict[int, str]] = {
    index: gesture
    for index, gesture in enumerate(GESTURE_CLASSES)
}


def is_valid_gesture(gesture: str) -> bool:
    """
    Check whether a gesture name belongs to the
    predefined gesture classes.
    """
    return isinstance(gesture, str) and gesture in GESTURE_TO_LABEL


def is_valid_label(label: int) -> bool:
    """
    Check whether a numerical label is valid.
    Boolean values are explicitly rejected.
    """
    return (
        isinstance(label, int)
        and not isinstance(label, bool)
        and label in LABEL_TO_GESTURE
    )


def get_gesture_label(gesture: str) -> int:
    """
    Return the numerical label associated with a gesture.

    Raises:
        ValueError: If the gesture is not predefined.
    """
    if not is_valid_gesture(gesture):
        raise ValueError(f"Unknown gesture: {gesture!r}")

    return GESTURE_TO_LABEL[gesture]


def get_gesture_name(label: int) -> str:
    """
    Return the gesture name associated with a numerical label.

    Raises:
        ValueError: If the label is invalid.
    """
    if not is_valid_label(label):
        raise ValueError(f"Invalid gesture label: {label!r}")

    return LABEL_TO_GESTURE[label]
