import math
import numpy as np
from typing import List, Dict, Optional
from utility import validate_landmark, clamp_landmark, calculate_angle, sort_feedback_by_anatomical_order


class UttanasanaEvaluator:
    """
    Evaluator for Uttanasana (Standing Forward Bend).
    Checks forward bend angle, leg straightness, and head position.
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
        27: "left_ankle",
        28: "right_ankle",
    }

    # Thresholds in degrees
    FORWARD_BEND_MIN_ANGLE = 70     # Minimum angle between torso and vertical line (smaller = more forward bend)
    LEG_STRAIGHTNESS_MIN_ANGLE = 160  # Knee angle indicating mostly straight legs
    HEAD_ALIGNMENT_MAX_Y_DIFF = 0.1  # Max vertical offset of nose from hips (normalized units)

    def check_forward_bend(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Checks how deep the forward bend is by measuring angle between torso and vertical axis.
        """

        try:
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            left_hip, right_hip = landmarks[23], landmarks[24]

            if not all(validate_landmark(pt) for pt in (left_shoulder, right_shoulder, left_hip, right_hip)):
                return "Incomplete shoulder or hip landmarks for forward bend check."

            # Midpoint of shoulders and hips to approximate torso line vector
            mid_shoulder = np.array([(left_shoulder["x"] + right_shoulder["x"]) / 2,
                                     (left_shoulder["y"] + right_shoulder["y"]) / 2])
            mid_hip = np.array([(left_hip["x"] + right_hip["x"]) / 2,
                                (left_hip["y"] + right_hip["y"]) / 2])

            # Vector from hips to shoulders (torso direction)
            torso_vec = mid_shoulder - mid_hip
            # Vertical vector pointing straight up (negative y direction)
            vertical_vec = np.array([0, -1])

            # Calculate angle between torso vector and vertical
            dot_product = np.dot(torso_vec, vertical_vec)
            torso_length = np.linalg.norm(torso_vec)
            vertical_length = 1  # unit vector

            if torso_length == 0:
                return "Torso length zero - invalid landmarks."

            angle_rad = math.acos(np.clip(dot_product / torso_length, -1.0, 1.0))
            angle_deg = math.degrees(angle_rad)

            if angle_deg > self.FORWARD_BEND_MIN_ANGLE:
                # Not bent enough forward
                for idx in (11, 12, 23, 24):
                    correctness[idx] = False
                return f"Forward bend not deep enough (torso angle={angle_deg:.1f}°)"

        except Exception as e:
            return f"Forward bend check error: {e}"

        return None

    def check_leg_straightness(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Checks if legs are mostly straight by measuring knee angles.
        """

        try:
            left_hip, left_knee, left_ankle = landmarks[23], landmarks[25], landmarks[27]
            right_hip, right_knee, right_ankle = landmarks[24], landmarks[26], landmarks[28]

            if not all(validate_landmark(pt) for pt in (left_hip, left_knee, left_ankle, right_hip, right_knee, right_ankle)):
                return "Incomplete leg landmarks for leg straightness check."

            left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)

            if (left_knee_angle is not None and left_knee_angle < self.LEG_STRAIGHTNESS_MIN_ANGLE) or \
               (right_knee_angle is not None and right_knee_angle < self.LEG_STRAIGHTNESS_MIN_ANGLE):
                for idx in (25, 26):
                    correctness[idx] = False
                return f"Legs are bent (knee angles: left={left_knee_angle:.1f}°, right={right_knee_angle:.1f}°)"

        except Exception as e:
            return f"Leg straightness check error: {e}"

        return None

    def check_head_position(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Checks if the head (nose) is lowered properly relative to hips.
        """

        try:
            nose = landmarks[0]
            left_hip, right_hip = landmarks[23], landmarks[24]

            if not all(validate_landmark(pt) for pt in (nose, left_hip, right_hip)):
                return "Incomplete landmarks for head position check."

            mid_hip_y = (left_hip["y"] + right_hip["y"]) / 2
            # Nose y should be lower (greater y value) than hips y by a threshold
            if (nose["y"] - mid_hip_y) < self.HEAD_ALIGNMENT_MAX_Y_DIFF:
                correctness[0] = False
                return "Head is not lowered sufficiently."

        except Exception as e:
            return f"Head position check error: {e}"

        return None

    def analyze_posture(self, landmarks: List[dict], image_height: int):
        """
        Analyze the Uttanasana posture using pose landmarks.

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
        for check in [self.check_forward_bend, self.check_leg_straightness, self.check_head_position]:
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
