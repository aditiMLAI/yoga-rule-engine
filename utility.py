import math
import numpy as np
from typing import Optional,Union,List


def landmarks_to_keypoints(landmarks: list, landmark_names: dict, correctness: dict) -> list:
    """
    Convert a list of landmark dicts to keypoints with x, y, visibility, part name, and correctness.

    Args:
        landmarks (list): List of landmark dicts, each with at least 'x' and 'y'.
        landmark_names (dict): Mapping from index to landmark name.
        correctness (dict): Mapping from index to correctness boolean.

    Returns:
        list: List of keypoints dictionaries.
    """
    keypoints = []
    for i, lm in enumerate(landmarks):
        if i in landmark_names:
            keypoints.append({
                "x": lm["x"],
                "y": lm["y"],
                "visibility": lm.get("visibility", 0.0),
                "part": landmark_names[i],
                "correct": correctness.get(i, True)
            })
    return keypoints


def clamp_landmark(landmark: dict) -> dict:
    """
    Clamp landmark x, y, and visibility values between 0 and 1.

    Args:
        landmark (dict): Landmark dict with 'x', 'y', and optionally 'visibility'.

    Returns:
        dict: Landmark dict with clamped values.
    """
    return {
        "x": max(0.0, min(1.0, landmark.get("x", 0.0))),
        "y": max(0.0, min(1.0, landmark.get("y", 0.0))),
        "visibility": max(0.0, min(1.0, landmark.get("visibility", 0.0)))
    }

def calculate_angle(a: dict, b: dict, c: dict) -> Optional[float]:

    """
    Calculate the angle (in degrees) at point b formed by points a and c.

    Args:
        a, b, c (dict): Landmark dicts with 'x' and 'y'.

    Returns:
        float or None: Angle in degrees or None if calculation is not possible.
    """
    try:
        ba = np.array([a['x'] - b['x'], a['y'] - b['y']])
        bc = np.array([c['x'] - b['x'], c['y'] - b['y']])
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        return np.degrees(np.arccos(cosine_angle))
    except (ZeroDivisionError, KeyError, TypeError):
        return None


def calculate_shoulder_alignment_angle(left_shoulder: dict, right_shoulder: dict) -> Union[float, None]:

    """
    Calculate the horizontal angle between the left and right shoulders.

    Args:
        left_shoulder, right_shoulder (dict): Landmarks with 'x' and 'y'.

    Returns:
        float or None: Angle in degrees or None if inputs invalid.
    """
    try:
        dx = right_shoulder['x'] - left_shoulder['x']
        dy = right_shoulder['y'] - left_shoulder['y']
        angle_rad = math.atan2(dy, dx)
        angle_deg = abs(math.degrees(angle_rad))
        return angle_deg
    except KeyError:
        return None


def landmarks_visible(*points: dict) -> bool:
    """
    Check if all provided landmarks have valid 'x' and 'y' keys.

    Args:
        *points (dict): One or more landmark dicts.

    Returns:
        bool: True if all landmarks have 'x' and 'y'.
    """
    return all(isinstance(pt, dict) and "x" in pt and "y" in pt for pt in points)

from typing import List, Union

def sort_feedback_by_anatomical_order(feedback: List[Union[str, tuple]]) -> List[Union[str, tuple]]:
    """
    Sorts posture feedback top-down in anatomical order (head to toe),
    including support for tuple messages and plural body parts.
    Automatically adds a default 'good posture' message if feedback is empty.
    """

    # Provide default feedback if no issues found
    if not feedback:
        return ["Good posture! Keep it up."]

    # Define anatomical order from top (head) to bottom (feet)
    anatomical_order = [
        "eyes", "eye", "nose", "ear",
        "shoulder", "elbow", "wrist", "hand",
        "chest", "spine", "torso",
        "hip",
        "thigh", "knee", "leg",
        "ankle", "foot", "toe"
    ]

    # Create a keyword-to-priority mapping (handle plural forms too)
    part_to_priority = {}
    for i, part in enumerate(anatomical_order):
        part_to_priority[part] = i
        part_to_priority[part + "s"] = i  # e.g. wrists, hands

    # Assign a priority to each feedback string or tuple
    def get_priority(msg: Union[str, tuple]) -> int:
        text = msg[0] if isinstance(msg, tuple) else msg
        text = text.lower()
        for part, priority in part_to_priority.items():
            if part in text:
                return priority
        return len(anatomical_order) + 1  # Put unknown parts last

    # Return feedback sorted by anatomical priority
    return sorted(feedback, key=get_priority)


def validate_landmark(landmark: dict, keys: tuple = ("x", "y")) -> bool:
    if not isinstance(landmark, dict):
        print("Invalid type for landmark")
        return False

    for k in keys:
        if k not in landmark:
            print(f"Missing key {k}")
            return False
        if not isinstance(landmark[k], (int, float)):
            print(f"Invalid type for {k}: {landmark[k]}")
            return False
        if np.isnan(landmark[k]):
            print(f"{k} is NaN")
            return False

    visibility = landmark.get("visibility", 1.0)
    print(f"Visibility: {visibility}")
    if not isinstance(visibility, (float, int)):
        print("Visibility not float/int")
        return False
    if visibility < 0.4:
        print("Visibility too low")
        return False

    return True


def check_prayer_hand_position(landmarks):
        """
        Checks if hands are in a prayer position:
        - Wrists should be close together relative to shoulder width.
        - Hands should be positioned at heart level or above shoulders.

        Args:
            landmarks (List[dict]): Pose landmarks.

        Returns:
            Optional[str]: Feedback string if posture is incorrect, else None.
        """
        try:
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            left_wrist = landmarks[15]
            right_wrist = landmarks[16]

            # Estimate heart level as midpoint between shoulders
            chest_y = (left_shoulder["y"] + right_shoulder["y"]) / 2
            shoulder_y = min(left_shoulder["y"], right_shoulder["y"])

            # Calculate distance between wrists
            hand_distance = np.sqrt(
                (left_wrist["x"] - right_wrist["x"]) ** 2 +
                (left_wrist["y"] - right_wrist["y"]) ** 2
            )

            # Normalize wrist distance by shoulder width
            shoulder_width = np.sqrt(
                (left_shoulder["x"] - right_shoulder["x"]) ** 2 +
                (left_shoulder["y"] - right_shoulder["y"]) ** 2
            )
            if shoulder_width == 0:
                return "Shoulder width zero — cannot normalize hand distance."

            hand_distance_normalized = hand_distance / shoulder_width
            # Add this print for debugging:
            print(f"Normalized hand distance: {hand_distance_normalized:.2f}")
            # Check wrist closeness (scaled threshold)
            if hand_distance_normalized > 0.4:
                return "Adjust Hands - Bring wrists closer together in a prayer position"

            # Check vertical position of wrists
            if left_wrist["y"] > chest_y + 0.05 and right_wrist["y"] > chest_y + 0.05:
                return "Adjust Hands - Raise them to chest level or above shoulders"

            if left_wrist["y"] > shoulder_y + 0.15 and right_wrist["y"] > shoulder_y + 0.15:
                return "Adjust Hands - Hands are too low for prayer position"

            return None  # All good

        except (KeyError, IndexError, TypeError, ZeroDivisionError) as e:
            return f"Prayer hands check error: {e}"

def check_palm_togetherness(
    left_hand_landmarks,
    right_hand_landmarks,
    img_width: int,
    img_height: int,
    threshold: float = 0.05
) -> Optional[str]:
    if not left_hand_landmarks or not right_hand_landmarks:
        return "Could not detect both hands."

    fingertip_ids = [4, 8, 12, 16, 20]  # Thumb tip, index, middle, ring, pinky fingertips
    distances = []

    for tip_id in fingertip_ids:
        lx = left_hand_landmarks[tip_id]["x"] * img_width
        ly = left_hand_landmarks[tip_id]["y"] * img_height
        rx = right_hand_landmarks[tip_id]["x"] * img_width
        ry = right_hand_landmarks[tip_id]["y"] * img_height
        dist = np.sqrt((lx - rx) ** 2 + (ly - ry) ** 2)
        distances.append(dist)

    avg_distance = np.mean(distances)

    if avg_distance > threshold * img_width:
        return f"Palms are apart by average fingertip distance: {avg_distance:.2f}. Bring them closer."

    return None

def calculate_score(self, correctness):
        total_points = len(correctness)
        correct_points = sum(1 for v in correctness.values() if v)
        score = (correct_points / total_points) * 100  # score as percentage
        return round(score, 2)


def calculate_score(correctness: dict, keypoints: list) -> float:
    """
    Calculate the accuracy score based on correctness of key landmarks.

    Args:
        correctness (dict): Mapping from keypoint index to True/False correctness.
        keypoints (list): List of keypoint indices to consider for scoring.

    Returns:
        float: Score percentage (0-100).
    """
    if not keypoints:
        return 0.0

    total = len(keypoints)
    correct_count = sum(1 for idx in keypoints if correctness.get(idx, False) is True)

    score = (correct_count / total) * 100
    return round(score, 2)

# utility.py

def is_visible(landmark, threshold=0.5):
    x, y = landmark.get("x", 0), landmark.get("y", 0)
    visible = landmark.get("visibility", 0.0)
    return (
        0 <= x <= 1 and
        0 <= y <= 1 and
        visible >= threshold
    )
