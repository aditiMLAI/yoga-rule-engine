import numpy as np
from typing import List, Dict, Optional
from utility import landmarks_to_keypoints, calculate_angle, calculate_shoulder_alignment_angle, clamp_landmark,sort_feedback_by_anatomical_order,calculate_score,is_visible
import math
from utility import validate_landmark


class TreePoseEvaluator:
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

    KNEE_STRAIGHT_ANGLE_THRESHOLD = 160
    LIFTED_KNEE_MIN_BEND = 20
    LIFTED_KNEE_MAX_BEND = 60
    FOOT_VERTICAL_DIFF_MIN = 0.03
    FOOT_DISTANCE_FROM_HIP_MAX = 0.3
    HIP_LEVEL_THRESHOLD = 0.05
    SHOULDER_LEVEL_ANGLE_THRESHOLD = 173
    SHOULDER_TENSE_DISTANCE_THRESHOLD = 0.1
    SHOULDER_RELAXED_ANGLE_THRESHOLD = 174
    SPINE_NOSE_SHOULDER_X_THRESHOLD = 0.05
    SPINE_SHOULDER_HIP_X_THRESHOLD = 0.07
    CHEST_LIFTED_Y_OFFSET = 0.1
    FOOT_TO_THIGH_DISTANCE_THRESHOLD = 0.4
    GAZE_Y_DIFF_THRESHOLD = 0.02


    def check_knee_alignment(self, landmarks: List[dict], supporting_leg: str, correctness: Dict[int, bool]) -> Optional[str]:
        try:
            if supporting_leg == "right":
                hip_idx, knee_idx, ankle_idx = 24, 26, 28
                side = "Right"
            else:
                hip_idx, knee_idx, ankle_idx = 23, 25, 27
                side = "Left"
            hip, knee, ankle = landmarks[hip_idx], landmarks[knee_idx], landmarks[ankle_idx]
            if not all(validate_landmark(pt) for pt in (hip, knee, ankle)):
                return f"{side} leg landmarks incomplete, skipping knee alignment check."
            angle = calculate_angle(hip, knee, ankle)
            if angle is not None and angle < self.KNEE_STRAIGHT_ANGLE_THRESHOLD:
                for idx in (hip_idx, knee_idx, ankle_idx):
                    correctness[idx] = False
                return f"{side} supporting knee not straight enough (angle={angle:.1f})"
        except Exception as e:
            return f"{side} knee check error: {e}"
        return None

    def check_lifted_knee_angle(self, landmarks: List[dict], supporting_leg: str, correctness: Dict[int, bool]) -> \
    Optional[str]:
        try:
            if supporting_leg == "right":
                hip_idx, knee_idx, ankle_idx = 23, 25, 27
                side = "Left"
            else:
                hip_idx, knee_idx, ankle_idx = 24, 26, 28
                side = "Right"

            hip, knee, ankle = landmarks[hip_idx], landmarks[knee_idx], landmarks[ankle_idx]

            if not all(validate_landmark(pt) for pt in (hip, knee, ankle)):
                return f"{side} lifted leg landmarks incomplete, skipping lifted knee check."

            angle = calculate_angle(hip, knee, ankle)

            if angle is not None:
                # Knee too bent (angle too small)
                if angle < self.LIFTED_KNEE_MIN_BEND:
                    for idx in (hip_idx, knee_idx, ankle_idx):
                        correctness[idx] = False
                    return f"{side} lifted knee too bent (angle={angle:.1f})"

                # Knee too straight (angle too large)
                if angle > self.LIFTED_KNEE_MAX_BEND:
                    for idx in (hip_idx, knee_idx, ankle_idx):
                        correctness[idx] = False
                    return f"{side} lifted knee too straight (angle={angle:.1f})"

        except Exception as e:
            return f"{side} lifted knee check error: {e}"

        return None

    def check_lifted_foot_position(self, landmarks: List[dict], supporting_leg: str, correctness: Dict[int, bool]) -> \
    Optional[str]:
        try:
            if supporting_leg == "right":
                lifted_foot_idx, knee_idx, hip_idx = 31, 25, 23  # Left foot lifted
                lifted_side = "Left"
            else:
                lifted_foot_idx, knee_idx, hip_idx = 32, 26, 24  # Right foot lifted
                lifted_side = "Right"

            lifted_foot = landmarks[lifted_foot_idx]
            knee = landmarks[knee_idx]
            hip = landmarks[hip_idx]

            if not all(validate_landmark(pt) for pt in (lifted_foot, knee, hip)):
                return f"{lifted_side} foot landmarks incomplete, skipping foot placement check."

            # Vertical difference: foot vs knee
            vertical_diff = knee["y"] - lifted_foot["y"]  # positive if foot is above knee

            # Horizontal distance from foot to line between hip and knee (approx. inner thigh)
            def point_line_distance(px, py, x1, y1, x2, y2):
                # Distance from point (px,py) to line segment (x1,y1)-(x2,y2)
                line_mag = np.hypot(x2 - x1, y2 - y1)
                if line_mag < 1e-6:
                    return np.hypot(px - x1, py - y1)
                u = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / (line_mag ** 2)
                u = max(0, min(1, u))
                ix = x1 + u * (x2 - x1)
                iy = y1 + u * (y2 - y1)
                return np.hypot(px - ix, py - iy)

            horiz_dist_to_thigh = point_line_distance(
                lifted_foot["x"], lifted_foot["y"],
                hip["x"], hip["y"],
                knee["x"], knee["y"]
            )

            # Allow small negative vertical_diff (foot may be slightly below knee in coordinates)
            MIN_VERTICAL_DIFF = -0.05  # relax threshold
            MAX_HORIZONTAL_DIST = 0.15  # tuned threshold for foot near thigh

            if vertical_diff < MIN_VERTICAL_DIFF and horiz_dist_to_thigh > MAX_HORIZONTAL_DIST:
                correctness[lifted_foot_idx] = False
                correctness[knee_idx] = False
                return f"{lifted_side} foot placement too low and far from inner thigh (vertical_diff={vertical_diff:.3f}, horiz_dist={horiz_dist_to_thigh:.3f})"

            if horiz_dist_to_thigh > MAX_HORIZONTAL_DIST:
                correctness[lifted_foot_idx] = False
                correctness[hip_idx] = False
                correctness[knee_idx] = False
                return f"{lifted_side} foot placement too far from inner thigh (horizontal distance={horiz_dist_to_thigh:.3f})"

        except Exception as e:
            return f"{lifted_side} foot check error: {e}"

        return None

    def check_hip_alignment(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        try:
            left_hip, right_hip = landmarks[23], landmarks[24]
            if not all(validate_landmark(pt) for pt in (left_hip, right_hip)):
                return "Hip landmarks incomplete, skipping hip alignment check."
            hip_y_diff = abs(left_hip["y"] - right_hip["y"])
            if hip_y_diff > self.HIP_LEVEL_THRESHOLD:
                correctness[23] = False
                correctness[24] = False
                return f"Hips not level (vertical difference={hip_y_diff:.3f})"
        except Exception as e:
            return f"Hip alignment check error: {e}"
        return None

    def check_shoulder_alignment(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        try:
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            if not all(validate_landmark(pt) for pt in (left_shoulder, right_shoulder)):
                return "Shoulder landmarks incomplete, skipping shoulder alignment check."
            angle = calculate_shoulder_alignment_angle(left_shoulder, right_shoulder)
            if angle is not None and angle < self.SHOULDER_LEVEL_ANGLE_THRESHOLD:
                correctness[11] = False
                correctness[12] = False
                return f"Shoulders not level (angle={angle:.1f}°)"
        except Exception as e:
            return f"Shoulder alignment check error: {e}"
        return None

    def check_shoulder_relaxation(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        try:
            left_shoulder, right_shoulder, nose = landmarks[11], landmarks[12], landmarks[0]

            if not all(validate_landmark(pt) for pt in (left_shoulder, right_shoulder, nose)):
                return "Shoulder or nose landmarks incomplete, skipping shoulder relaxation check."

            left_dist = np.linalg.norm([
                left_shoulder["x"] - nose["x"],
                left_shoulder["y"] - nose["y"]
            ])

            right_dist = np.linalg.norm([
                right_shoulder["x"] - nose["x"],
                right_shoulder["y"] - nose["y"]
            ])

            min_dist = min(left_dist, right_dist)

            shoulder_width = np.linalg.norm([
                left_shoulder["x"] - right_shoulder["x"],
                left_shoulder["y"] - right_shoulder["y"]
            ])

            nose_to_shoulder_ratio = min_dist / shoulder_width
            angle = calculate_shoulder_alignment_angle(left_shoulder, right_shoulder)
            print("shoulders :")
            print(min_dist)
            print(shoulder_width)
            print(nose_to_shoulder_ratio)
            print(angle)

           # if min_dist < self.SHOULDER_TENSE_DISTANCE_THRESHOLD or (angle is not None and angle < self.SHOULDER_RELAXED_ANGLE_THRESHOLD):
            if 0.4 <= nose_to_shoulder_ratio <= 0.6 or (
                    angle is not None and angle < self.SHOULDER_RELAXED_ANGLE_THRESHOLD):
                correctness[11] = False
                correctness[12] = False
                msg = (f"Shoulders appear tense or shrugged "
                       f"(nose-to-shoulder ratio={nose_to_shoulder_ratio:.3f}, angle={angle:.1f}°)")
                print("DEBUG: Returning message:", msg)
                return msg


        except Exception as e:
            return f"Shoulder relaxation check error: {e}"
        return None

    def check_spine_alignment(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        try:
            nose, left_shoulder, right_shoulder, left_hip, right_hip = landmarks[0], landmarks[11], landmarks[12], landmarks[23], landmarks[24]
            if not all(validate_landmark(pt) for pt in (nose, left_shoulder, right_shoulder, left_hip, right_hip)):
                return "Spine-related landmarks incomplete, skipping spine alignment check."
            mid_shoulder_x = (left_shoulder["x"] + right_shoulder["x"]) / 2
            mid_hip_x = (left_hip["x"] + right_hip["x"]) / 2
            if abs(nose["x"] - mid_shoulder_x) > self.SPINE_NOSE_SHOULDER_X_THRESHOLD:
                correctness[0] = False
                correctness[11] = False
                correctness[12] = False
                return "Nose not aligned with shoulders"
            if abs(mid_shoulder_x - mid_hip_x) > self.SPINE_SHOULDER_HIP_X_THRESHOLD:
                correctness[11] = False
                correctness[12] = False
                correctness[23] = False
                correctness[24] = False
                return "Shoulders not aligned with hips"
        except Exception as e:
            return f"Spine alignment check error: {e}"
        return None

    def check_chest_lift(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        try:
            left_shoulder, right_shoulder, left_hip, right_hip = landmarks[11], landmarks[12], landmarks[23], landmarks[24]
            if not all(validate_landmark(pt) for pt in (left_shoulder, right_shoulder, left_hip, right_hip)):
                return "Chest lift landmarks incomplete, skipping chest lift check."
            shoulder_avg_y = (left_shoulder["y"] + right_shoulder["y"]) / 2
            hip_avg_y = (left_hip["y"] + right_hip["y"]) / 2
            if hip_avg_y - shoulder_avg_y < self.CHEST_LIFTED_Y_OFFSET:
                for idx in (11, 12, 23, 24):
                    correctness[idx] = False
                return "Chest not lifted enough"
        except Exception as e:
            return f"Chest lift check error: {e}"
        return None

    def check_foot_to_thigh_distance(self, landmarks: List[dict], supporting_leg: str, correctness: Dict[int, bool]) -> \
    Optional[str]:
        try:
            if supporting_leg == "right":
                lifted_foot_idx, knee_idx, hip_idx = 31, 25, 23  # Left foot, left knee, left hip
                side = "Left"
            else:
                lifted_foot_idx, knee_idx, hip_idx = 32, 26, 24  # Right foot, right knee, right hip
                side = "Right"

            lifted_foot = landmarks[lifted_foot_idx]
            knee = landmarks[knee_idx]
            hip = landmarks[hip_idx]

            if not all(validate_landmark(pt) for pt in (lifted_foot, knee, hip)):
                return f"{side} lifted foot, knee, or hip landmark missing."

            # Compute 2D distance from lifted foot to hip
            foot_to_hip_dist = np.linalg.norm([
                lifted_foot["x"] - hip["x"],
                lifted_foot["y"] - hip["y"]
            ])

            # Compute thigh length (hip to knee)
            thigh_length = np.linalg.norm([
                hip["x"] - knee["x"],
                hip["y"] - knee["y"]
            ])

            if thigh_length == 0:
                return f"{side} thigh length is zero, cannot normalize foot distance."

            # Normalize distance
            normalized_dist = foot_to_hip_dist / thigh_length

            # Threshold — tune this value based on your observations
            if normalized_dist > 1.4 and lifted_foot['y'] > knee['y']:
                correctness[lifted_foot_idx] = False
                correctness[hip_idx] = False
                return f"{side} foot too far from thigh (normalized distance={normalized_dist:.3f})"

        except Exception as e:
            return f"{side} foot-thigh distance check error: {e}"

        return None

    def check_prayer_hand_position(self, landmarks):
        """
        Checks if hands are in a prayer position:
        - Wrists should be close together.
        - Hands should be positioned at heart level or above shoulders.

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

            # Calculate distance between wrists
            hand_distance = np.sqrt(
                (left_wrist["x"] - right_wrist["x"]) ** 2 +
                (left_wrist["y"] - right_wrist["y"]) ** 2
            )

            # Check wrist closeness
            if hand_distance > 0.18:
                return "Adjust Hands - Bring wrists closer together in a prayer position"

            # Accept hands:
            # - At heart level (slightly above chest_y)
            # - Or above shoulders (i.e., wrists are higher in image)
            if (
                    left_wrist["y"] > chest_y + 0.05 and  # too low
                    right_wrist["y"] > chest_y + 0.05
            ):
                return "Adjust Hands - Raise them to chest level or above shoulders"

            # If everything is fine
            return None

        except (KeyError, IndexError, TypeError) as e:
            return f"Prayer hands check error: {e}"

    def check_gaze_direction(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        try:
            left_eye, right_eye = landmarks[2], landmarks[5]
            if not all(validate_landmark(pt) for pt in (left_eye, right_eye)):
                return "Eye landmarks incomplete, skipping gaze check."
            y_diff = abs(left_eye["y"] - right_eye["y"])
            if y_diff > self.GAZE_Y_DIFF_THRESHOLD:
                correctness[2] = False
                correctness[5] = False
                return f"Eyes not level (gaze may not be forward, diff={y_diff:.3f})"
        except Exception as e:
            return f"Gaze direction check error: {e}"
        return None

    def analyze_posture(self, landmarks: List[dict], image_height: int):
        """
        Analyze posture and return feedback and detailed keypoint evaluation.

        Args:
            landmarks (List[dict]): Pose landmarks with 'x', 'y', and optionally 'visibility'.
            image_height (int): Height of the input image (can be used if needed).

        Returns:
            Tuple[List[str], List[dict]]:
                feedback - list of feedback strings
                keypoints - list of dicts with x, y, part, correct
        """
        # Clamp landmark values
        landmarks = [clamp_landmark(lm) for lm in landmarks]

        # Determine supporting leg based on ankle y positions
        left_ankle_y = landmarks[27].get("y", 1.0)
        right_ankle_y = landmarks[28].get("y", 1.0)
        supporting_leg = "left" if left_ankle_y > right_ankle_y else "right"

        # Initialize correctness dictionary
        correctness = {idx: True for idx in self.LANDMARK_NAMES}
        feedback = []

        # Run evaluation checks
        checks = [
            self.check_knee_alignment,
            self.check_lifted_knee_angle,
            self.check_lifted_foot_position,
            self.check_hip_alignment,
            self.check_shoulder_alignment,
            self.check_shoulder_relaxation,
            self.check_spine_alignment,
            self.check_chest_lift,
            self.check_foot_to_thigh_distance,
            self.check_gaze_direction,
        ]


        # Define key landmark indices
        key_indices = [0, 2,5,11, 12, 13,14,15,16,23, 24, 25, 26, 27, 28, 31, 32]

        # Mark key landmarks as incorrect if not visible
        for idx in key_indices:
            if not is_visible(landmarks[idx]):
                correctness[idx] = False

        for check_fn in checks:
            if "supporting_leg" in check_fn.__code__.co_varnames:
                msg = check_fn(landmarks, supporting_leg, correctness)
            else:
                msg = check_fn(landmarks, correctness)
            if msg:
                feedback.append(msg)

        # Add prayer hand position check
        prayer_msg = self.check_prayer_hand_position(landmarks)
        if prayer_msg:
            feedback.append(prayer_msg)

        score = calculate_score(correctness, key_indices)
        # Generate final keypoints list
        keypoints_output = []
        for idx, lm in enumerate(landmarks):
            part_name = self.LANDMARK_NAMES.get(idx, f"part_{idx}")
            keypoints_output.append({
                "x": lm["x"],
                "y": lm["y"],
                "part": part_name,
                "correct": correctness.get(idx, True)
            })
        # Sort feedback before returning
        feedback = sort_feedback_by_anatomical_order(feedback)
        return feedback, keypoints_output,score

