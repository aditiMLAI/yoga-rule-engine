import numpy as np
from typing import List, Dict, Optional
from utility import landmarks_to_keypoints, calculate_angle, calculate_shoulder_alignment_angle, clamp_landmark, sort_feedback_by_anatomical_order
from utility import validate_landmark


class SukhasanaPoseEvaluator:
    """
    Evaluator class for Sukhasana (Easy Pose) yoga posture.
    Checks correctness of key joint angles, alignment, and hand positions.
    """

    LANDMARK_NAMES = {
        0: "nose",
        2: "left_eye",
        5: "right_eye",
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
        31: "left_foot_index",
        32: "right_foot_index"
    }

    # Thresholds for joint angles and distances in the Sukhasana pose
    HIP_ANGLE_THRESHOLD_MIN = 70       # Minimum hip joint angle in degrees (legs folded)
    HIP_ANGLE_THRESHOLD_MAX = 110      # Maximum hip joint angle
    KNEE_ANGLE_THRESHOLD = 100         # Knee angle threshold to ensure legs are bent correctly
    SPINE_VERTICAL_ANGLE_THRESHOLD = 10  # Allowed deviation from vertical spine (degrees)
    HAND_ON_KNEE_DISTANCE_THRESHOLD = 0.15  # Max distance between wrist and knee for hands on knees
    SHOULDER_ALIGNMENT_ANGLE_THRESHOLD = 175  # Shoulders roughly level within this angle
    FOOT_POSITION_DISTANCE_THRESHOLD = 0.25  # Feet should be near inner thighs (normalized distance)

    def check_hip_angle(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Check if hips are properly flexed (legs folded cross-legged).
        Uses the angle formed at hip by knee and torso.
        """
        try:
            left_hip, left_knee, left_ankle = landmarks[23], landmarks[25], landmarks[27]
            right_hip, right_knee, right_ankle = landmarks[24], landmarks[26], landmarks[28]

            # Validate landmarks exist and are reliable
            if not all(validate_landmark(pt) for pt in (left_hip, left_knee, left_ankle, right_hip, right_knee, right_ankle)):
                return "Hip or knee landmarks incomplete, skipping hip angle check."

            # Calculate left hip angle (hip-knee-ankle)
            left_hip_angle = calculate_angle(left_knee, left_hip, left_ankle)
            # Calculate right hip angle
            right_hip_angle = calculate_angle(right_knee, right_hip, right_ankle)

            # Check if angles are within the expected range for Sukhasana (moderate hip flexion)
            if left_hip_angle is not None and not (self.HIP_ANGLE_THRESHOLD_MIN <= left_hip_angle <= self.HIP_ANGLE_THRESHOLD_MAX):
                for idx in (23, 25, 27):
                    correctness[idx] = False
                return f"Left hip angle not suitable for Sukhasana (angle={left_hip_angle:.1f}°)"

            if right_hip_angle is not None and not (self.HIP_ANGLE_THRESHOLD_MIN <= right_hip_angle <= self.HIP_ANGLE_THRESHOLD_MAX):
                for idx in (24, 26, 28):
                    correctness[idx] = False
                return f"Right hip angle not suitable for Sukhasana (angle={right_hip_angle:.1f}°)"

        except Exception as e:
            return f"Hip angle check error: {e}"
        return None

    def check_knee_angle(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Verify the knees are bent sufficiently (close to folded).
        """
        try:
            left_hip, left_knee, left_ankle = landmarks[23], landmarks[25], landmarks[27]
            right_hip, right_knee, right_ankle = landmarks[24], landmarks[26], landmarks[28]

            if not all(validate_landmark(pt) for pt in (left_hip, left_knee, left_ankle, right_hip, right_knee, right_ankle)):
                return "Knee landmarks incomplete, skipping knee angle check."

            left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)

            # Knees should be bent - angle less than threshold
            if left_knee_angle is not None and left_knee_angle > self.KNEE_ANGLE_THRESHOLD:
                for idx in (25,):
                    correctness[idx] = False
                return f"Left knee not bent enough (angle={left_knee_angle:.1f}°)"

            if right_knee_angle is not None and right_knee_angle > self.KNEE_ANGLE_THRESHOLD:
                for idx in (26,):
                    correctness[idx] = False
                return f"Right knee not bent enough (angle={right_knee_angle:.1f}°)"

        except Exception as e:
            return f"Knee angle check error: {e}"
        return None

    def check_spine_vertical(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Checks if the spine is approximately vertical by comparing shoulder and hip x-coordinates.
        """
        try:
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            left_hip, right_hip = landmarks[23], landmarks[24]

            if not all(validate_landmark(pt) for pt in (left_shoulder, right_shoulder, left_hip, right_hip)):
                return "Spine landmarks incomplete, skipping spine verticality check."

            mid_shoulder_x = (left_shoulder["x"] + right_shoulder["x"]) / 2
            mid_hip_x = (left_hip["x"] + right_hip["x"]) / 2
            x_diff = abs(mid_shoulder_x - mid_hip_x)

            # Convert normalized x difference to an angle approximation (small angles)
            spine_angle_deviation = math.degrees(math.atan(x_diff / (landmarks[0]["y"] - mid_hip_x + 1e-6)))

            if spine_angle_deviation > self.SPINE_VERTICAL_ANGLE_THRESHOLD:
                for idx in (11, 12, 23, 24):
                    correctness[idx] = False
                return f"Spine not vertical enough (deviation={spine_angle_deviation:.1f}°)"

        except Exception as e:
            return f"Spine verticality check error: {e}"
        return None

    def check_hand_position(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Ensure hands are resting on knees or thighs in a relaxed Sukhasana position.
        Checks if wrists are close to corresponding knees.
        """
        try:
            left_wrist, right_wrist = landmarks[15], landmarks[16]
            left_knee, right_knee = landmarks[25], landmarks[26]

            if not all(validate_landmark(pt) for pt in (left_wrist, right_wrist, left_knee, right_knee)):
                return "Hand or knee landmarks incomplete, skipping hand position check."

            left_dist = np.linalg.norm([left_wrist["x"] - left_knee["x"], left_wrist["y"] - left_knee["y"]])
            right_dist = np.linalg.norm([right_wrist["x"] - right_knee["x"], right_wrist["y"] - right_knee["y"]])

            if left_dist > self.HAND_ON_KNEE_DISTANCE_THRESHOLD:
                correctness[15] = False
                correctness[25] = False
                return f"Left hand too far from knee (distance={left_dist:.3f})"

            if right_dist > self.HAND_ON_KNEE_DISTANCE_THRESHOLD:
                correctness[16] = False
                correctness[26] = False
                return f"Right hand too far from knee (distance={right_dist:.3f})"

        except Exception as e:
            return f"Hand position check error: {e}"
        return None

    def check_shoulder_alignment(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Verify shoulders are level (roughly horizontal).
        """
        try:
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]

            if not all(validate_landmark(pt) for pt in (left_shoulder, right_shoulder)):
                return "Shoulder landmarks incomplete, skipping shoulder alignment check."

            angle = calculate_shoulder_alignment_angle(left_shoulder, right_shoulder)
            if angle is not None and angle < self.SHOULDER_ALIGNMENT_ANGLE_THRESHOLD:
                correctness[11] = False
                correctness[12] = False
                return f"Shoulders not level (angle={angle:.1f}°)"

        except Exception as e:
            return f"Shoulder alignment check error: {e}"
        return None

    def check_foot_position(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        """
        Checks if feet are close to inner thighs (folded legs).
        Uses normalized distances between foot and hip/knee landmarks.
        """
        try:
            left_foot, right_foot = landmarks[31], landmarks[32]
            left_hip, left_knee = landmarks[23], landmarks[25]
            right_hip, right_knee = landmarks[24], landmarks[26]

            if not all(validate_landmark(pt) for pt in (left_foot, right_foot, left_hip, left_knee, right_hip, right_knee)):
                return "Foot or hip/knee landmarks incomplete, skipping foot position check."

            left_dist = np.linalg.norm([left_foot["x"] - left_hip["x"], left_foot["y"] - left_hip["y"]])
            right_dist = np.linalg.norm([right_foot["x"] - right_hip["x"], right_foot["y"] - right_hip["y"]])

            thigh_length_left = np.linalg.norm([left_hip["x"] - left_knee["x"], left_hip["y"] - left_knee["y"]])
            thigh_length_right = np.linalg.norm([right_hip["x"] - right_knee["x"], right_hip["y"] - right_knee["y"]])

            # Normalize distances by thigh length to handle different body sizes
            left_normalized = left_dist / (thigh_length_left + 1e-6)
            right_normalized = right_dist / (thigh_length_right + 1e-6)

            if left_normalized > self.FOOT_POSITION_DISTANCE_THRESHOLD:
                correctness[31] = False
                correctness[23] = False
                return f"Left foot too far from thigh (normalized distance={left_normalized:.3f})"

            if right_normalized > self.FOOT_POSITION_DISTANCE_THRESHOLD:
                correctness[32] = False
                correctness[24] = False
                return f"Right foot too far from thigh (normalized distance={right_normalized:.3f})"

        except Exception as e:
            return f"Foot position check error: {e}"
        return None

    def analyze_posture(self, landmarks: List[dict], image_height: int):
        """
        Analyze the Sukhasana posture using the provided landmarks.
        Returns a list of feedback messages and a list of keypoints with correctness flags.

        Args:
            landmarks (List[dict]): List of pose landmarks with 'x', 'y', and optionally 'visibility'.
            image_height (int): Height of the image (not directly used here but kept for compatibility).

        Returns:
            Tuple[List[str], List[dict]]: feedback messages and keypoints data.
        """
        # Clamp landmarks values between 0 and 1 to ensure normalized coordinates
        landmarks = [clamp_landmark(lm) for lm in landmarks]

        correctness = {idx: True for idx in self.LANDMARK_NAMES}  # Initialize all points as correct
        feedback = []

        # Sequentially run all checks, append feedback if any issue detected
        checks = [
            self.check_hip_angle,
            self.check_knee_angle,
            self.check_spine_vertical,
            self.check_hand_position,
            self.check_shoulder_alignment,
            self.check_foot_position,
        ]

        for check_fn in checks:
            msg = check_fn(landmarks, correctness)
            if msg:
                feedback.append(msg)

        # Generate keypoints output with correctness information
        keypoints_output = []
        for idx, lm in enumerate(landmarks):
            part_name = self.LANDMARK_NAMES.get(idx, f"part_{idx}")
            keypoints_output.append({
                "x": lm["x"],
                "y": lm["y"],
                "part": part_name,
                "correct": correctness.get(idx, True)
            })

        # Sort feedback to maintain anatomical order if needed
        feedback = sort_feedback_by_anatomical_order(feedback)

        return feedback, keypoints_output,score
