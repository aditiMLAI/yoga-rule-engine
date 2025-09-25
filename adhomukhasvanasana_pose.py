import numpy as np
from typing import List, Dict, Optional
from utility import validate_landmark, clamp_landmark, calculate_angle, sort_feedback_by_anatomical_order

class AdhoMukhaSvanasanaEvaluator:
    """
    Evaluator for Adho Mukha Svanasana (Downward-Facing Dog Pose).
    Checks body angle, leg straightness, arm straightness, and heel position.
    """

    LANDMARK_NAMES = {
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
        29: "left_heel",
        30: "right_heel",
    }

    # Angle thresholds (degrees)
    BACK_ANGLE_MIN = 40       # Minimum angle for torso relative to vertical (near 45-60 degrees)
    BACK_ANGLE_MAX = 70
    LEG_ANGLE_MIN = 160       # Knee angle for leg straightness (>160 degrees)
    ELBOW_ANGLE_MIN = 160     # Elbow angle for arm straightness (>160 degrees)
    HEEL_Y_THRESHOLD = 0.75   # Normalized y coordinate threshold for heels close to floor (y near 1 is bottom)

    def check_back_angle(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check the angle between hips, shoulders, and wrists to assess back alignment.
        """

        try:
            left_hip, right_hip = landmarks[23], landmarks[24]
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            left_wrist, right_wrist = landmarks[15], landmarks[16]

            if not all(validate_landmark(pt) for pt in (left_hip, right_hip, left_shoulder, right_shoulder, left_wrist, right_wrist)):
                return "Incomplete landmarks for back angle check."

            # Mid points
            mid_hip = np.array([(left_hip["x"] + right_hip["x"]) / 2, (left_hip["y"] + right_hip["y"]) / 2])
            mid_shoulder = np.array([(left_shoulder["x"] + right_shoulder["x"]) / 2, (left_shoulder["y"] + right_shoulder["y"]) / 2])
            mid_wrist = np.array([(left_wrist["x"] + right_wrist["x"]) / 2, (left_wrist["y"] + right_wrist["y"]) / 2])

            # Angle at shoulders between hips - shoulders - wrists
            angle = calculate_angle({"x": mid_hip[0], "y": mid_hip[1]},
                                    {"x": mid_shoulder[0], "y": mid_shoulder[1]},
                                    {"x": mid_wrist[0], "y": mid_wrist[1]})

            if angle is None:
                return "Cannot calculate back angle."

            if not (self.BACK_ANGLE_MIN <= angle <= self.BACK_ANGLE_MAX):
                for idx in (11, 12, 23, 24, 15, 16):
                    correctness[idx] = False
                return f"Back angle not ideal (angle={angle:.1f}°), should be between {self.BACK_ANGLE_MIN}° and {self.BACK_ANGLE_MAX}°."

        except Exception as e:
            return f"Back angle check error: {e}"

        return None

    def check_leg_straightness(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check if legs are straight by measuring knee angles.
        """

        try:
            # Left leg joints
            left_hip, left_knee, left_ankle = landmarks[23], landmarks[25], landmarks[27]
            # Right leg joints
            right_hip, right_knee, right_ankle = landmarks[24], landmarks[26], landmarks[28]

            if not all(validate_landmark(pt) for pt in (left_hip, left_knee, left_ankle, right_hip, right_knee, right_ankle)):
                return "Incomplete landmarks for leg straightness check."

            left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)

            if (left_knee_angle is None) or (right_knee_angle is None):
                return "Cannot calculate knee angles."

            if left_knee_angle < self.LEG_ANGLE_MIN or right_knee_angle < self.LEG_ANGLE_MIN:
                for idx in (25, 26):
                    correctness[idx] = False
                return f"Legs not straight enough (left knee angle={left_knee_angle:.1f}°, right knee angle={right_knee_angle:.1f}°)."

        except Exception as e:
            return f"Leg straightness check error: {e}"

        return None

    def check_elbow_straightness(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check if arms are straight by measuring elbow angles.
        """

        try:
            left_shoulder, left_elbow, left_wrist = landmarks[11], landmarks[13], landmarks[15]
            right_shoulder, right_elbow, right_wrist = landmarks[12], landmarks[14], landmarks[16]

            if not all(validate_landmark(pt) for pt in (left_shoulder, left_elbow, left_wrist, right_shoulder, right_elbow, right_wrist)):
                return "Incomplete landmarks for elbow straightness check."

            left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)

            if (left_elbow_angle is None) or (right_elbow_angle is None):
                return "Cannot calculate elbow angles."

            if left_elbow_angle < self.ELBOW_ANGLE_MIN or right_elbow_angle < self.ELBOW_ANGLE_MIN:
                for idx in (13, 14):
                    correctness[idx] = False
                return f"Arms not straight enough (left elbow angle={left_elbow_angle:.1f}°, right elbow angle={right_elbow_angle:.1f}°)."

        except Exception as e:
            return f"Elbow straightness check error: {e}"

        return None

    def check_heels_position(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check if heels are near the ground by comparing their y coordinate relative to hips.
        """

        try:
            left_heel, right_heel = landmarks[29], landmarks[30]
            left_hip, right_hip = landmarks[23], landmarks[24]

            if not all(validate_landmark(pt) for pt in (left_heel, right_heel, left_hip, right_hip)):
                return "Incomplete landmarks for heel position check."

            avg_heel_y = (left_heel["y"] + right_heel["y"]) / 2
            avg_hip_y = (left_hip["y"] + right_hip["y"]) / 2

            # Heels should be below hips and relatively close to bottom (near 1.0 normalized)
            if avg_heel_y > avg_hip_y - 0.05 and avg_heel_y < self.HEEL_Y_THRESHOLD:
                for idx in (29, 30):
                    correctness[idx] = False
                return "Heels should be closer to the ground (lower y coordinate)."

        except Exception as e:
            return f"Heel position check error: {e}"

        return None

    def analyze_posture(self, landmarks: List[dict], image_height: int):
        """
        Analyze Adho Mukha Svanasana posture using pose landmarks.

        Args:
            landmarks (List[dict]): List of pose landmarks with 'x', 'y', optionally 'visibility'.
            image_height (int): Height of the image.

        Returns:
            Tuple[List[str], List[dict]]: feedback messages and keypoints with correctness flags.
        """

        landmarks = [clamp_landmark(lm) for lm in landmarks]

        correctness = {idx: True for idx in self.LANDMARK_NAMES}
        feedback = []

        # Run checks
        for check in [self.check_back_angle, self.check_leg_straightness, self.check_elbow_straightness, self.check_heels_position]:
            message = check(landmarks, correctness)
            if message:
                feedback.append(message)

        # Format output keypoints
        keypoints_output = []
        for idx, lm in enumerate(landmarks):
            part_name = self.LANDMARK_NAMES.get(idx, f"part_{idx}")
            keypoints_output.append({
                "x": lm["x"],
                "y": lm["y"],
                "part": part_name,
                "correct": correctness.get(idx, True)
            })

        feedback = sort_feedback_by_anatomical_order(feedback)

        return feedback, keypoints_output
