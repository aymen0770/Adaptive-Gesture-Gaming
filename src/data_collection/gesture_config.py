"""Fixed gesture classes shared across the whole project.

The order must never change: it defines the numerical labels.
"""

GESTURE_CLASSES = (
    "Open_Palm",
    "Fist",
    "Thumb_Up",
    "Thumb_Down",
    "Pointing_Up",
    "Victory",
    "I_Love_You",
    "Rock",
)

NUM_GESTURES = len(GESTURE_CLASSES)
GESTURE_TO_LABEL = {name: i for i, name in enumerate(GESTURE_CLASSES)}
LABEL_TO_GESTURE = {i: name for name, i in GESTURE_TO_LABEL.items()}


def is_valid_gesture(gesture):
    return isinstance(gesture, str) and gesture in GESTURE_TO_LABEL


def is_valid_label(label):
    # bool is a subclass of int, so it is rejected explicitly.
    return (
        isinstance(label, int)
        and not isinstance(label, bool)
        and label in LABEL_TO_GESTURE
    )


def get_gesture_label(gesture):
    if not is_valid_gesture(gesture):
        raise ValueError(f"Unknown gesture: {gesture!r}")
    return GESTURE_TO_LABEL[gesture]


def get_gesture_name(label):
    if not is_valid_label(label):
        raise ValueError(f"Invalid gesture label: {label!r}")
    return LABEL_TO_GESTURE[label]
