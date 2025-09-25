import numpy as np
from typing import List, Dict, Optional
from utility import validate_landmark, clamp_landmark, calculate_angle, sort_feedback_by_anatomical_order

class AnandaBalasanaEvaluator:
    """
    Evaluator for Ananda Balasana (Happy Baby Pose).
    Checks if knees are bent and close to armpits,
    feet are flexed and held by hands, and hips are open.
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
    }

    # Thresholds and angle limits
    KNEE_TO_ARMPIT_MAX_DIST_RATIO = 0.15  # Max normalized distance between knees and armpits
    FOOT_FLEX_ANGLE_MIN = 90              # Minimum ankle dorsiflexion (foot flexed)
    HIP_OPEN_ANGLE_MIN = 30               # Minimal hip abduction angle (hip open)

    def check_knee_proximity_to_armpit(self, landmarks: List[dict], correctness: Dict[int, bool], image_width: int, image_height: int) -> Optional[str]:
        """
        Check if knees are close enough to armpits.
        Uses normalized Euclidean distance between knees and shoulders.
        """

        try:
            left_knee, right_knee = landmarks[25], landmarks[26]
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]

            if not all(validate_landmark(pt) for pt in (left_knee, right_knee, left_shoulder, right_shoulder)):
                return "Incomplete landmarks for knee proximity check."

            # Calculate normalized distance between left knee and left shoulder
            dist_left = np.linalg.norm(np.array([left_knee["x"], left_knee["y"]]) - np.array([left_shoulder["x"], left_shoulder["y"]]))
            dist_right = np.linalg.norm(np.array([right_knee["x"], right_knee["y"]]) - np.array([right_shoulder["x"], right_shoulder["y"]]))

            # Normalize by diagonal image size for scale independence
            diag = np.sqrt(image_width**2 + image_height**2)
            norm_dist_left = dist_left * diag
            norm_dist_right = dist_right * diag

            # Check distance threshold
            if norm_dist_left > self.KNEE_TO_ARMPIT_MAX_DIST_RATIO * diag or norm_dist_right > self.KNEE_TO_ARMPIT_MAX_DIST_RATIO * diag:
                correctness[25] = False
                correctness[26] = False
                return f"Knees too far from armpits (left: {norm_dist_left:.2f}px, right: {norm_dist_right:.2f}px)."

        except Exception as e:
            return f"Knee proximity check error: {e}"

        return None

    def check_foot_flexion(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check if feet are flexed (ankle dorsiflexion).
        Uses ankle angle between knee, ankle, and foot landmarks.
        """

        try:
            left_knee, left_ankle, left_foot = landmarks[25], landmarks[27], landmarks[29] if len(landmarks) > 29 else None
            right_knee, right_ankle, right_foot = landmarks[26], landmarks[28], landmarks[30] if len(landmarks) > 30 else None

            # Use only knee, ankle, and toes if foot landmark is available
            # If no toes landmark, use knee-ankle-horizontal vector for rough estimate

            def ankle_flexion_angle(knee, ankle, foot):
                if foot is None or not validate_landmark(foot):
                    # Approximate with horizontal vector
                    horiz_point = {"x": ankle["x"] + 0.1, "y": ankle["y"]}
                    return calculate_angle(knee, ankle, horiz_point)
                return calculate_angle(knee, ankle, foot)

            if not all(validate_landmark(pt) for pt in (left_knee, left_ankle, right_knee, right_ankle)):
                return "Incomplete landmarks for foot flexion check."

            left_angle = ankle_flexion_angle(left_knee, left_ankle, left_foot)
            right_angle = ankle_flexion_angle(right_knee, right_ankle, right_foot)

            if left_angle is None or right_angle is None:
                return "Cannot calculate foot flexion angles."

            if left_angle < self.FOOT_FLEX_ANGLE_MIN or right_angle < self.FOOT_FLEX_ANGLE_MIN:
                correctness[27] = False
                correctness[28] = False
                return f"Feet are not sufficiently flexed (left angle={left_angle:.1f}°, right angle={right_angle:.1f}°)."

        except Exception as e:
            return f"Foot flexion check error: {e}"

        return None

    def check_hip_open(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check hip abduction (opening) angle using knee-hip-hip or knee-hip-ankle angles.
        """

        try:
            left_hip, left_knee, left_ankle = landmarks[23], landmarks[25], landmarks[27]
            right_hip, right_knee, right_ankle = landmarks[24], landmarks[26], landmarks[28]

            if not all(validate_landmark(pt) for pt in (left_hip, left_knee, right_hip, right_knee)):
                return "Incomplete landmarks for hip open check."

            left_hip_angle = calculate_angle(left_knee, left_hip, right_hip)
            right_hip_angle = calculate_angle(right_knee, right_hip, left_hip)

            if left_hip_angle is None or right_hip_angle is None:
                return "Cannot calculate hip open angles."

            if left_hip_angle < self.HIP_OPEN_ANGLE_MIN or right_hip_angle < self.HIP_OPEN_ANGLE_MIN:
                correctness[23] = False
                correctness[24] = False
                return f"Hips not open enough (left hip angle={left_hip_angle:.1f}°, right hip angle={right_hip_angle:.1f}°)."

        except Exception as e:
            return f"Hip open check error: {e}"

        return None

    def analyze_posture(self, landmarks: List[dict], image_width: int, image_height: int):
        """
        Analyze Ananda Balasana posture using pose landmarks.

        Args:
            landmarks (List[dict]): List of pose landmarks with 'x', 'y'.
            image_width (int): Image width.
            image_height (int): Image height.

        Returns:
            Tuple[List[str], List[dict]]: Feedback messages and keypoints with correctness flags.
        """

        landmarks = [clamp_landmark(lm) for lm in landmarks]

        correctness = {idx: True for idx in self.LANDMARK_NAMES}
        feedback = []

        # Run pose checks
        for check in [self.check_knee_proximity_to_armpit, self.check_foot_flexion, self.check_hip_open]:
            msg = check(landmarks, correctness, image_width, image_height) if check == self.check_knee_proximity_to_armpit else check(landmarks, correctness)
            if msg:
                feedback.append(msg)

        # Prepare keypoints with correctness flags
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
