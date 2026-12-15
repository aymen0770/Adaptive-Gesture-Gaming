"""
file hada fih l7arakat li ghadi ykhdm bihom l project, w l order ta3hom ma ytbdlch psq howa li y3rf l labels numeriques T3hom

This file contains the movements that will be used in the project. Their order must remain unchanged because the model is responsible for identifying their corresponding numerical labels
"""

GESTURE_CLASSES = (
    "Open_Palm", # 0
    "Fist", # 1
    "Thumb_Up", # 2
    "Thumb_Down", # 3
    "Pointing_Up", # 4
    "Victory",# 5
    "I_Love_You",# 6
    "Rock",# 7
)

NUM_GESTURES = len(GESTURE_CLASSES) # 8 7arakat
GESTURE_TO_LABEL = {name: i for i, name in enumerate(GESTURE_CLASSES)} # ml ism ll numerique ta3 l gesture
LABEL_TO_GESTURE = {i: name for name, i in GESTURE_TO_LABEL.items()} # ml numerique ll ism ta3 l gesture


def is_valid_gesture(gesture): # ychof ida l ism ta3 l gesture kayna wla la
    return isinstance(gesture, str) and gesture in GESTURE_TO_LABEL


def is_valid_label(label): # ychof ida l label numerique ta3 l gesture kayn wla la
    return (
        isinstance(label, int)
        and not isinstance(label, bool)
        and label in LABEL_TO_GESTURE
    )


def get_gesture_label(gesture): # ydir l ism ta3 l gesture ll label numerique ta3ha
    if not is_valid_gesture(gesture):
        raise ValueError(f"Unknown gesture: {gesture!r}")
    return GESTURE_TO_LABEL[gesture]


def get_gesture_name(label): # ydir l label numerique ta3 l gesture ll ism ta3ha
    if not is_valid_label(label):
        raise ValueError(f"Invalid gesture label: {label!r}")
    return LABEL_TO_GESTURE[label]
