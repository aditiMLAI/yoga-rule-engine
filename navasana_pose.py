import numpy as np
from typing import List, Dict, Optional
from utility import validate_landmark, clamp_landmark, calculate_angle, sort_feedback_by_anatomical_order, is_visible, calculate_score

class NavasanaPoseEvaluator:
    """
    Evaluator for Navasana (Boat Pose).
    Checks torso lean angle, leg straightness, arm extension, and overall posture alignment.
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

    VISIBILITY_THRESHOLD = 0.5  # Minimum visibility to consider landmark valid

    # Angle thresholds (degrees)
    TORSO_LEAN_MIN = 40    # Torso leaning backward between 40 and 70 degrees from vertical
    TORSO_LEAN_MAX = 70
    LEG_ANGLE_MIN = 160    # Knee angle for legs to be straight enough
    ELBOW_ANGLE_MIN = 160  # Arms extended straight

    def _choose_side(self, landmarks: List[dict], indices: Dict[str, int]) -> Optional[str]:
        """
        Helper to choose left or right side based on visibility.
        Args:
            landmarks: list of landmarks
            indices: dict with keys 'left' and 'right' mapping to landmark indices for the side
        Returns:
            'left', 'right', or None if neither side is sufficiently visible.
        """
        left_visible = all(is_visible(landmarks[idx]) and landmarks[idx].get("visibility", 0) >= self.VISIBILITY_THRESHOLD for idx in indices['left'])
        right_visible = all(is_visible(landmarks[idx]) and landmarks[idx].get("visibility", 0) >= self.VISIBILITY_THRESHOLD for idx in indices['right'])

        if left_visible and right_visible:
            # Choose side with higher average visibility
            left_avg_vis = np.mean([landmarks[idx].get("visibility", 0) for idx in indices['left']])
            right_avg_vis = np.mean([landmarks[idx].get("visibility", 0) for idx in indices['right']])
            return 'left' if left_avg_vis >= right_avg_vis else 'right'
        elif left_visible:
            return 'left'
        elif right_visible:
            return 'right'
        else:
            return None

    def check_torso_lean(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check torso lean angle by measuring angle between hips and shoulders on the visible side.
        """

        try:
            # Choose side based on visibility
            side = self._choose_side(landmarks, {'left': [11, 23], 'right': [12, 24]})
            if side is None:
                return "Neither left nor right torso landmarks are sufficiently visible for torso lean check."

            if side == 'left':
                shoulder_idx, hip_idx = 11, 23
            else:
                shoulder_idx, hip_idx = 12, 24

            shoulder = landmarks[shoulder_idx]
            hip = landmarks[hip_idx]

            if not validate_landmark(shoulder) or not validate_landmark(hip):
                return "Incomplete landmarks for torso lean check."

            # Vector from hip to shoulder
            torso_vec = np.array([shoulder["x"] - hip["x"], shoulder["y"] - hip["y"]])

            # Vertical vector pointing downwards from hip
            vertical_vec = np.array([0, 1])  # Using a simple downward vertical vector

            norm_torso = np.linalg.norm(torso_vec)
            if norm_torso == 0:
                return "Cannot calculate torso lean angle due to zero-length vector."

            # Calculate angle between torso vector and vertical vector
            cos_angle = np.dot(torso_vec, vertical_vec) / norm_torso
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(cos_angle))

            if not (self.TORSO_LEAN_MIN <= angle_deg <= self.TORSO_LEAN_MAX):
                correctness[shoulder_idx] = False
                correctness[hip_idx] = False
                return f"Torso lean angle is off (angle={angle_deg:.1f}°), should be between {self.TORSO_LEAN_MIN}° and {self.TORSO_LEAN_MAX}°."

        except Exception as e:
            return f"Torso lean check error: {e}"

        return None

    def check_leg_straightness(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check if legs are straight by measuring knee angles on the visible side.
        """

        try:
            # Choose side based on visibility
            side = self._choose_side(landmarks, {'left': [23, 25, 27], 'right': [24, 26, 28]})
            if side is None:
                return "Neither left nor right leg landmarks are sufficiently visible for leg straightness check."

            if side == 'left':
                hip_idx, knee_idx, ankle_idx = 23, 25, 27
            else:
                hip_idx, knee_idx, ankle_idx = 24, 26, 28

            hip, knee, ankle = landmarks[hip_idx], landmarks[knee_idx], landmarks[ankle_idx]

            if not validate_landmark(hip) or not validate_landmark(knee) or not validate_landmark(ankle):
                return "Incomplete landmarks for leg straightness check."

            knee_angle = calculate_angle(hip, knee, ankle)
            if knee_angle is None:
                return "Cannot calculate knee angle."

            if knee_angle < self.LEG_ANGLE_MIN:
                correctness[knee_idx] = False
                return f"Leg not straight enough (knee angle={knee_angle:.1f}°)."

        except Exception as e:
            return f"Leg straightness check error: {e}"

        return None

    def check_arm_extension(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check if arms are extended forward and straight on the visible side.
        """

        try:
            # Choose side based on visibility
            side = self._choose_side(landmarks, {'left': [11, 13, 15], 'right': [12, 14, 16]})
            if side is None:
                return "Neither left nor right arm landmarks are sufficiently visible for arm extension check."

            if side == 'left':
                shoulder_idx, elbow_idx, wrist_idx = 11, 13, 15
            else:
                shoulder_idx, elbow_idx, wrist_idx = 12, 14, 16

            shoulder, elbow, wrist = landmarks[shoulder_idx], landmarks[elbow_idx], landmarks[wrist_idx]

            if not validate_landmark(shoulder) or not validate_landmark(elbow) or not validate_landmark(wrist):
                return "Incomplete landmarks for arm extension check."

            elbow_angle = calculate_angle(shoulder, elbow, wrist)
            if elbow_angle is None:
                return "Cannot calculate elbow angle."

            if elbow_angle < self.ELBOW_ANGLE_MIN:
                correctness[elbow_idx] = False
                return f"Arm is not straight enough (elbow angle={elbow_angle:.1f}°)."

        except Exception as e:
            return f"Arm extension check error: {e}"

        return None

    def analyze_posture(self, landmarks: List[dict], image_height: int):
        """
        Analyze Navasana posture using pose landmarks.

        Args:
            landmarks (List[dict]): List of pose landmarks with 'x', 'y', optionally 'visibility'.
            image_height (int): Height of the image.

        Returns:
            Tuple[List[str], List[dict], float]: feedback messages, keypoints with correctness flags, and score.
        """

        landmarks = [clamp_landmark(lm) for lm in landmarks]

        correctness = {idx: True for idx in self.LANDMARK_NAMES}
        feedback = []

        # Run checks
        for check in [self.check_torso_lean, self.check_leg_straightness, self.check_arm_extension]:
            message = check(landmarks, correctness)
            if message:
                feedback.append(message)

        # Mark key landmarks as incorrect if not visible
        key_indices = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
        for idx in key_indices:
            landmark = landmarks[idx]
            if not is_visible(landmark) or landmark.get("visibility", 0) < self.VISIBILITY_THRESHOLD:
                part_name = self.LANDMARK_NAMES.get(idx, f"part_{idx}")
                visibility = landmark.get("visibility", 0.0)
                print(f"Landmark '{part_name}' (index {idx}) not visible. Visibility: {visibility:.2f}")
                correctness[idx] = False

        score = calculate_score(correctness, key_indices)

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

        return feedback, keypoints_output, score
