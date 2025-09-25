import math
import numpy as np
from typing import List, Dict, Optional
from utility import validate_landmark, clamp_landmark, calculate_angle, sort_feedback_by_anatomical_order


class BhujangasanaEvaluator:
    """
    Evaluator for Bhujangasana (Cobra Pose).
    Checks back arch, elbow bend, shoulder position, and head tilt.
    """

    LANDMARK_NAMES = {
        0: "nose",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
    }

    # Thresholds and expected ranges (angles in degrees)
    BACK_ARCH_MIN_ANGLE = 160      # Angle between hips-shoulders-nose; higher means good arch
    ELBOW_BEND_MIN_ANGLE = 60      # Minimum angle at elbow (less than 60° means too bent)
    ELBOW_BEND_MAX_ANGLE = 130     # Max angle at elbow to confirm some bend (too straight is bad)
    HEAD_TILT_MIN_ANGLE = 10       # Minimum head tilt backward angle to be considered correct
    SHOULDER_EAR_MAX_DISTANCE = 0.15  # Max distance (normalized) between shoulder and ear to ensure shoulders down

    def check_back_arch(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Checks if the back is arched by measuring angle at the shoulders between hips and nose.
        """

        try:
            left_hip, right_hip = landmarks[23], landmarks[24]
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            nose = landmarks[0]

            if not all(validate_landmark(pt) for pt in (left_hip, right_hip, left_shoulder, right_shoulder, nose)):
                return "Incomplete landmarks for back arch check."

            # Midpoint landmarks to simplify angle calculation
            mid_hip = np.array([(left_hip["x"] + right_hip["x"]) / 2, (left_hip["y"] + right_hip["y"]) / 2])
            mid_shoulder = np.array([(left_shoulder["x"] + right_shoulder["x"]) / 2, (left_shoulder["y"] + right_shoulder["y"]) / 2])
            nose_point = np.array([nose["x"], nose["y"]])

            # Calculate angle at shoulders between hips-mid_shoulder-nose
            angle = calculate_angle({"x": mid_hip[0], "y": mid_hip[1]},
                                    {"x": mid_shoulder[0], "y": mid_shoulder[1]},
                                    {"x": nose_point[0], "y": nose_point[1]})

            if angle is None:
                return "Cannot calculate back arch angle."

            if angle < self.BACK_ARCH_MIN_ANGLE:
                for idx in (11, 12, 23, 24, 0):
                    correctness[idx] = False
                return f"Back arch not sufficient (angle={angle:.1f}°)"

        except Exception as e:
            return f"Back arch check error: {e}"

        return None

    def check_elbow_bend(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Checks if elbows are bent correctly.
        """

        try:
            left_shoulder, left_elbow, left_wrist = landmarks[11], landmarks[13], landmarks[15]
            right_shoulder, right_elbow, right_wrist = landmarks[12], landmarks[14], landmarks[16]

            if not all(validate_landmark(pt) for pt in (left_shoulder, left_elbow, left_wrist, right_shoulder, right_elbow, right_wrist)):
                return "Incomplete landmarks for elbow bend check."

            left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)

            if (left_elbow_angle is None) or (right_elbow_angle is None):
                return "Cannot calculate elbow angles."

            # Elbow should be somewhat bent but not overly straight or overly bent
            if not (self.ELBOW_BEND_MIN_ANGLE <= left_elbow_angle <= self.ELBOW_BEND_MAX_ANGLE) or \
               not (self.ELBOW_BEND_MIN_ANGLE <= right_elbow_angle <= self.ELBOW_BEND_MAX_ANGLE):
                for idx in (13, 14):
                    correctness[idx] = False
                return f"Elbows not bent properly (left={left_elbow_angle:.1f}°, right={right_elbow_angle:.1f}°)"

        except Exception as e:
            return f"Elbow bend check error: {e}"

        return None

    def check_head_tilt(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Checks if head is tilted backward relative to shoulders.
        """

        try:
            nose = landmarks[0]
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]

            if not all(validate_landmark(pt) for pt in (nose, left_shoulder, right_shoulder)):
                return "Incomplete landmarks for head tilt check."

            mid_shoulder_y = (left_shoulder["y"] + right_shoulder["y"]) / 2
            # Head y less than shoulders y means head tilted backward (remember y goes down)
            if nose["y"] > mid_shoulder_y - 0.02:  # Slight offset for tolerance
                correctness[0] = False
                return "Head not tilted backward sufficiently."

        except Exception as e:
            return f"Head tilt check error: {e}"

        return None

    def analyze_posture(self, landmarks: List[dict], image_height: int):
        """
        Analyze the Bhujangasana posture using pose landmarks.

        Args:
            landmarks (List[dict]): List of pose landmarks with 'x', 'y', and optionally 'visibility'.
            image_height (int): Height of the image.

        Returns:
            Tuple[List[str], List[dict]]: feedback messages and keypoints with correctness flags.
        """

        # Clamp landmark coordinates to [0,1] range
        landmarks = [clamp_landmark(lm) for lm in landmarks]

        correctness = {idx: True for idx in self.LANDMARK_NAMES}  # Initially all correct
        feedback = []

        # Perform checks and collect feedback messages
        for check in [self.check_back_arch, self.check_elbow_bend, self.check_head_tilt]:
            message = check(landmarks, correctness)
            if message:
                feedback.append(message)

        # Prepare output keypoints with correctness info
        keypoints_output = []
        for idx, lm in enumerate(landmarks):
            part_name = self.LANDMARK_NAMES.get(idx, f"part_{idx}")
            keypoints_output.append({
                "x": lm["x"],
                "y": lm["y"],
                "part": part_name,
                "correct": correctness.get(idx, True)
            })

        # Sort feedback by anatomical order if needed
        feedback = sort_feedback_by_anatomical_order(feedback)

        return feedback, keypoints_output
