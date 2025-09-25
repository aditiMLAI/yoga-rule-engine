import numpy as np
import math
from typing import List, Dict, Optional
from utility import validate_landmark, calculate_angle, clamp_landmark, sort_feedback_by_anatomical_order,calculate_score,is_visible

class ArdhaMatsyendrasanaPoseEvaluator:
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
    SPINE_TWIST_ANGLE_MIN = 40
    SPINE_TWIST_ANGLE_MAX = 90
    LEG_CROSS_ANGLE_THRESHOLD_MIN = 20
    LEG_CROSS_ANGLE_THRESHOLD_MAX = 50
    ARM_POSITION_DISTANCE_THRESHOLD = 0.2
    STABILIZING_ARM_DISTANCE_THRESHOLD = 0.15
    ANKLE_TO_KNEE_DISTANCE_THRESHOLD = 0.10

    def check_spine_twist(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        try:
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            left_hip, right_hip = landmarks[23], landmarks[24]
            if not all(validate_landmark(pt) for pt in (left_shoulder, right_shoulder, left_hip, right_hip)):
                return "Incomplete shoulder or hip landmarks for spine twist check."
            shoulder_vec = np.array([right_shoulder["x"] - left_shoulder["x"], right_shoulder["y"] - left_shoulder["y"]])
            hip_vec = np.array([right_hip["x"] - left_hip["x"], right_hip["y"] - left_hip["y"]])
            dot_product = np.dot(shoulder_vec, hip_vec)
            mag_product = np.linalg.norm(shoulder_vec) * np.linalg.norm(hip_vec) + 1e-6
            angle_rad = math.acos(np.clip(dot_product / mag_product, -1.0, 1.0))
            angle_deg = math.degrees(angle_rad)
            twist_angle = abs(90 - angle_deg)
            if not (self.SPINE_TWIST_ANGLE_MIN <= twist_angle <= self.SPINE_TWIST_ANGLE_MAX):
                for idx in (11, 12, 23, 24):
                    correctness[idx] = False
                return f"Torso twist angle not sufficient (angle={twist_angle:.1f}°)"
        except Exception as e:
            return f"Spine twist check error: {e}"
        return None

    def check_leg_crossing(self, landmarks: List[dict], correctness: Dict[int, bool],
                           right_leg_crossed_confirmed: bool = False) -> Optional[str]:
        try:
            left_hip, left_knee, left_ankle = landmarks[23], landmarks[25], landmarks[27]
            right_hip, right_knee, right_ankle = landmarks[24], landmarks[26], landmarks[28]
            if not all(validate_landmark(pt) for pt in
                       (left_hip, left_knee, left_ankle, right_hip, right_knee, right_ankle)):
                return "Incomplete leg landmarks for leg crossing check."

            left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
            print("right_knee_angle")
            print(right_knee_angle)
            print("left_knee_angle")
            print(left_knee_angle)
            SUPPORTING_LEG_ANGLE_THRESHOLD = 70
            SUPPORTING_LEG_MIN_ANGLE = 30

            # Determine leg crossing based on ankle-to-opposite-knee x-position
            left_leg_crossed = left_ankle["x"] < right_knee["x"] #and left_knee_angle is not None and left_knee_angle >= self.LEG_CROSS_ANGLE_THRESHOLD_MIN and left_knee_angle <= self.LEG_CROSS_ANGLE_THRESHOLD_MAX and left_knee_angle < right_knee_angle
            right_leg_crossed = right_ankle["x"] > left_knee["x"] #and right_knee_angle is not None and right_knee_angle >= self.LEG_CROSS_ANGLE_THRESHOLD_MIN and right_knee_angle <= self.LEG_CROSS_ANGLE_THRESHOLD_MAX and right_knee_angle < left_knee_angle
            print("left_leg_crossed")
            print(left_leg_crossed)
            print("right_leg_crossed")
            print(right_leg_crossed)
            feedback = []
            if left_knee["visibility"] < 0.5 or right_knee["visibility"] < 0.5:
                return "Knees are not visible clearly."
            if right_leg_crossed:
                if left_knee_angle is not None:
                    if left_knee_angle > SUPPORTING_LEG_ANGLE_THRESHOLD:
                        correctness[25] = False
                        feedback.append("Bend your left knee more to support your posture.")
                    elif left_knee_angle < SUPPORTING_LEG_MIN_ANGLE:
                        correctness[25] = False
                        feedback.append("Don't bend your left knee too much; bend it moderately.")

                dist_right_ankle_to_left_knee = np.linalg.norm([
                    right_ankle["x"] - left_knee["x"],
                    right_ankle["y"] - left_knee["y"]
                ])
                print("dist_right_ankle_to_left_knee",dist_right_ankle_to_left_knee)
                if dist_right_ankle_to_left_knee > self.ANKLE_TO_KNEE_DISTANCE_THRESHOLD:
                    correctness[28] = False
                    correctness[25] = False
                    if right_ankle["x"] <= left_knee["x"]:
                        feedback.append("Your right leg is crossing well — just bring it closer to the left knee.")
                    else:
                        feedback.append("Move your right ankle more rightward to rest near your left knee.")
                return " ".join(feedback) if feedback else None

            elif left_leg_crossed:
                if right_knee_angle is not None:
                    if right_knee_angle > SUPPORTING_LEG_ANGLE_THRESHOLD:
                        correctness[26] = False
                        feedback.append("Bend your right knee more to support your posture")
                    elif right_knee_angle < SUPPORTING_LEG_MIN_ANGLE:
                        correctness[26] = False
                        feedback.append("Don't bend your left knee too much; bend it moderately.")

                dist_left_ankle_to_right_knee = np.linalg.norm([
                    left_ankle["x"] - right_knee["x"],
                    left_ankle["y"] - right_knee["y"]
                ])
                if dist_left_ankle_to_right_knee > self.ANKLE_TO_KNEE_DISTANCE_THRESHOLD:
                    correctness[27] = False
                    correctness[26] = False
                    if left_ankle["x"] > right_knee["x"]:
                        feedback.append("Your left ankle is crossing well — just bring it closer to the right knee.")
                    else:
                        feedback.append("Move your left ankle more leftward to rest near your right knee.")

                return " ".join(feedback) if feedback else None
            else:
                return " ".join(feedback) if feedback else "Neither knee bent sufficiently for crossed leg position."

        except Exception as e:
            return f"Leg crossing check error: {e}"

    def check_stabilizing_arm(self, landmarks: List[dict], correctness: Dict[int, bool], stabilizing_side: str) -> \
    Optional[str]:
        shoulder_idx = 11 if stabilizing_side == "left" else 12
        elbow_idx = 13 if stabilizing_side == "left" else 14
        wrist_idx = 15 if stabilizing_side == "left" else 16
        hip_idx = 23 if stabilizing_side == "left" else 24

        shoulder = landmarks[shoulder_idx]
        elbow = landmarks[elbow_idx]
        hip = landmarks[hip_idx]

        if not all(validate_landmark(lm) for lm in [shoulder, elbow, hip]):
            return None

        dist_elbow_hip = np.linalg.norm([elbow["x"] - hip["x"], elbow["y"] - hip["y"]])
        elbow_behind_hip = (elbow["x"] <= hip["x"]) if stabilizing_side == "left" else (elbow["x"] >= hip["x"])

        if dist_elbow_hip > self.STABILIZING_ARM_DISTANCE_THRESHOLD or not elbow_behind_hip:
            correctness[elbow_idx] = False
            correctness[hip_idx] = False
            return f"Keep your {stabilizing_side} arm bent behind your back near the hip for support."

        return None

    def check_arm_position(self, landmarks: List[dict], correctness: Dict[int, bool],
                           leg_cross_msg: Optional[str] = None) -> Optional[str]:
        try:
            left_wrist, right_wrist = landmarks[15], landmarks[16]
            left_knee, right_knee = landmarks[25], landmarks[26]
            left_hip, right_hip = landmarks[23], landmarks[24]

            missing_parts = []
            for idx, lm in [(15, left_wrist), (16, right_wrist), (23, left_hip), (24, right_hip), (25, left_knee),
                            (26, right_knee)]:
                if not lm or "x" not in lm or "y" not in lm:
                    missing_parts.append(self.LANDMARK_NAMES.get(idx, f"part_{idx}"))

            if missing_parts:
                return f"Incomplete landmarks for arm position check: {', '.join(missing_parts)}"

            dist_left_wrist_to_right_knee = np.linalg.norm([
                left_wrist["x"] - right_knee["x"],
                left_wrist["y"] - right_knee["y"]
            ])
            dist_right_wrist_to_left_knee = np.linalg.norm([
                right_wrist["x"] - left_knee["x"],
                right_wrist["y"] - left_knee["y"]
            ])

            left_leg_crossed = leg_cross_msg and "Left leg appears" in leg_cross_msg
            right_leg_crossed = leg_cross_msg and "Right leg appears" in leg_cross_msg

            if left_leg_crossed:
                if dist_left_wrist_to_right_knee > self.ARM_POSITION_DISTANCE_THRESHOLD:
                    correctness[15] = False
                    correctness[26] = False
                    return "Place your left hand near your right knee to support the twist."

                stabilizing_feedback = self.check_stabilizing_arm(landmarks, correctness, stabilizing_side="right")
                if stabilizing_feedback:
                    return stabilizing_feedback

            elif right_leg_crossed:
                if dist_right_wrist_to_left_knee > self.ARM_POSITION_DISTANCE_THRESHOLD:
                    correctness[16] = False
                    correctness[25] = False
                    return "Place your right hand near your left knee to support the twist."

                stabilizing_feedback = self.check_stabilizing_arm(landmarks, correctness, stabilizing_side="left")
                if stabilizing_feedback:
                    return stabilizing_feedback

            else:
                if dist_left_wrist_to_right_knee > self.ARM_POSITION_DISTANCE_THRESHOLD and dist_right_wrist_to_left_knee > self.ARM_POSITION_DISTANCE_THRESHOLD:
                    correctness[15] = False
                    correctness[16] = False
                    return "Place your hands near the opposite knees to support the twist."

        except Exception as e:
            return f"Arm position check error: {e}"

        return None

    def check_neck_twist(self, landmarks: List[dict], correctness: Dict[int, bool]) -> Optional[str]:
        try:
            left_shoulder, right_shoulder = landmarks[11], landmarks[12]
            nose = landmarks[0]

            missing_shoulders = []
            if not validate_landmark(left_shoulder):
                missing_shoulders.append("left_shoulder")
            if not validate_landmark(right_shoulder):
                missing_shoulders.append("right_shoulder")
            if not validate_landmark(nose):
                return "Nose landmark not visible, skipping neck twist check."

            if missing_shoulders:
                return f"Missing landmark(s) for neck twist check: {', '.join(missing_shoulders)}"

            neck_x = (left_shoulder["x"] + right_shoulder["x"]) / 2
            neck_y = (left_shoulder["y"] + right_shoulder["y"]) / 2

            neck_to_nose_vec = np.array([nose["x"] - neck_x, nose["y"] - neck_y])
            shoulder_vec = np.array(
                [right_shoulder["x"] - left_shoulder["x"], right_shoulder["y"] - left_shoulder["y"]])

            dot_product = np.dot(neck_to_nose_vec, shoulder_vec)
            mag_product = np.linalg.norm(neck_to_nose_vec) * np.linalg.norm(shoulder_vec) + 1e-6
            angle_rad = math.acos(np.clip(dot_product / mag_product, -1.0, 1.0))
            angle_deg = math.degrees(angle_rad)

            neck_twist_angle = abs(90 - angle_deg)

            NECK_TWIST_MIN = 20
            NECK_TWIST_MAX = 90

            if not (NECK_TWIST_MIN <= neck_twist_angle <= NECK_TWIST_MAX):
                for idx in (0, 11, 12):
                    correctness[idx] = False
                return f"Neck twist angle not sufficient (angle={neck_twist_angle:.1f}°). Turn your head more towards the twist."

        except Exception as e:
            return f"Neck twist check error: {e}"

        return None

    def check_wrist_visibility(self, landmarks: List[dict], leg_cross_msg: Optional[str],
                               correctness: Dict[int, bool]) -> Optional[str]:
        VISIBILITY_THRESHOLD = 0.1
        left_wrist = landmarks[15]
        right_wrist = landmarks[16]
        left_hip = landmarks[23]
        right_hip = landmarks[24]

        missing_parts = []
        for idx, lm in [(15, left_wrist), (16, right_wrist), (23, left_hip), (24, right_hip)]:
            if not lm or "x" not in lm or "y" not in lm:
                missing_parts.append(self.LANDMARK_NAMES.get(idx, f"part_{idx}"))
        if missing_parts:
            return f"Incomplete landmarks for wrist visibility check: {', '.join(missing_parts)}"

        body_center_x = (left_hip["x"] + right_hip["x"]) / 2
        right_wrist_behind_back = right_wrist["x"] < body_center_x
        left_wrist_behind_back = left_wrist["x"] > body_center_x
        left_wrist_visible = left_wrist.get("visibility", 1.0) > VISIBILITY_THRESHOLD
        right_wrist_visible = right_wrist.get("visibility", 1.0) > VISIBILITY_THRESHOLD

        left_leg_crossed = leg_cross_msg and "Left leg appears" in leg_cross_msg
        right_leg_crossed = leg_cross_msg and "Right leg appears" in leg_cross_msg

        if not (left_leg_crossed or right_leg_crossed):
            try:
                left_knee_angle = calculate_angle(landmarks[23], landmarks[25], landmarks[27])
                right_knee_angle = calculate_angle(landmarks[24], landmarks[26], landmarks[28])
                left_leg_crossed = (
                            left_knee_angle is not None and left_knee_angle <= self.LEG_CROSS_ANGLE_THRESHOLD_MIN and left_knee_angle >= self.LEG_CROSS_ANGLE_THRESHOLD_MAX and
                            landmarks[27]["x"] < body_center_x - 0.05 and landmarks[25]["x"] < body_center_x - 0.05)
                right_leg_crossed = (
                            right_knee_angle is not None and right_knee_angle <= self.LEG_CROSS_ANGLE_THRESHOLD_MIN and right_knee_angle >= self.LEG_CROSS_ANGLE_THRESHOLD_MAX and
                            landmarks[28]["x"] > body_center_x + 0.05 and landmarks[26]["x"] > body_center_x + 0.05)
            except Exception:
                pass

        if right_leg_crossed:
            if not right_wrist_behind_back:
                correctness[16] = False
                return "Right wrist should be behind your back to support the twist."
            if not left_wrist_visible:
                correctness[15] = False
                return "Left wrist is not clearly visible near the right knee."
            return None
        elif left_leg_crossed:
            if not left_wrist_behind_back:
                correctness[15] = False
                return "Left wrist should be behind your back to support the twist."
            if not right_wrist_visible:
                correctness[16] = False
                return "Right wrist is not clearly visible near the left knee."
            return None
        else:
            if right_wrist_behind_back or left_wrist_behind_back:
                correctness[15] = left_wrist_behind_back
                correctness[16] = right_wrist_behind_back
                return "Both wrists should be visible in front, not behind your back."
            if not left_wrist_visible:
                correctness[15] = False
                return "Left wrist is not clearly visible."
            if not right_wrist_visible:
                correctness[16] = False
                return "Right wrist is not clearly visible."
            return None

    def analyze_posture(self, landmarks: List[dict], image_height: int, right_leg_crossed_confirmed: bool = False):
        landmarks = [clamp_landmark(lm) for lm in landmarks]
        correctness = {idx: True for idx in range(len(landmarks))}

        # 👇 Print body part, x, y, visibility, and correctness
        for idx, lm in enumerate(landmarks):
            part_name = self.LANDMARK_NAMES.get(idx, f"part_{idx}")
            visibility = lm.get("visibility", 1.0)
            correct = correctness.get(idx, True)
            print(
                f"[Keypoint] Part: {part_name:15s} | x: {lm['x']:.3f} | y: {lm['y']:.3f} | "
                f"visibility: {visibility:.2f} | correct: {correct}"
            )

        feedback_by_category = {
            "legs_feet_knee": [],
            "hands_wrist_arms": [],
            "spinal_neck": []
        }

        leg_feedback = self.check_leg_crossing(landmarks, correctness, right_leg_crossed_confirmed)
        if leg_feedback and not leg_feedback.startswith(("Left leg appears", "Right leg appears")):
            feedback_by_category["legs_feet_knee"].append(leg_feedback)

        # wrist_visibility_feedback = self.check_wrist_visibility(landmarks, leg_feedback, correctness)
        # if wrist_visibility_feedback:
        #     feedback_by_category["hands_wrist_arms"].append(wrist_visibility_feedback)
        #
        # arm_feedback = self.check_arm_position(landmarks, correctness, leg_cross_msg=leg_feedback)
        # if arm_feedback:
        #     feedback_by_category["hands_wrist_arms"].append(arm_feedback)
        #
        # spine_feedback = self.check_spine_twist(landmarks, correctness)
        # if spine_feedback:
        #     feedback_by_category["spinal_neck"].append(spine_feedback)
        #
        # neck_feedback = self.check_neck_twist(landmarks, correctness)
        # if neck_feedback:
        #     feedback_by_category["spinal_neck"].append(neck_feedback)

        feedback = []
        for category in ["legs_feet_knee", "hands_wrist_arms", "spinal_neck"]:
            feedback.extend(feedback_by_category[category])
        if not feedback:
            feedback.append("Good posture! Keep it up.")

        key_indices = [0,11, 12, 13, 14, 15, 16,23,24,25,26,27,28]

        # Mark key landmarks as incorrect if not visible
        for idx in key_indices:
            if not is_visible(landmarks[idx]):
                correctness[idx] = False

        score = calculate_score(correctness, key_indices)
        keypoints_output = []
        for idx, lm in enumerate(landmarks):
            part_name = self.LANDMARK_NAMES.get(idx, f"part_{idx}")
            keypoints_output.append({
                "x": lm["x"],
                "y": lm["y"],
                "part": part_name,
                "correct": correctness.get(idx, True)
            })

        return feedback, keypoints_output,score
