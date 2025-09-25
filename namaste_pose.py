import numpy as np
from typing import List, Tuple
from utility import calculate_score,is_visible

from utility import (
    clamp_landmark,
    validate_landmark,
    sort_feedback_by_anatomical_order,
    check_prayer_hand_position,
    check_palm_togetherness,
)

class NamastePoseEvaluator:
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
    }

    def analyze_posture(
        self,
        landmarks: List[dict],
        image_height: int,
        **kwargs
    ) -> Tuple[List[str], List[dict]]:
        image_width = kwargs.get("image_width")
        left_hand_landmarks = kwargs.get("left_hand_landmarks")
        right_hand_landmarks = kwargs.get("right_hand_landmarks")

        landmarks = [clamp_landmark(lm) for lm in landmarks]

        correctness = {idx: True for idx in self.LANDMARK_NAMES}
        feedback = []

        # Calculate heart level early if shoulders are valid
        heart_level_y = None
        if all(validate_landmark(lm) for lm in [landmarks[11], landmarks[12]]):
            heart_level_y = (landmarks[11]["y"] + landmarks[12]["y"]) / 2
        else:
            feedback.append("Shoulder landmarks incomplete; skipping palm and elbow position checks.")

        # Prayer hand position check
        prayer_msg = check_prayer_hand_position(landmarks)
        if prayer_msg:
            feedback.append(prayer_msg)
            correctness[15] = False
            correctness[16] = False

        # Palm closeness check
        if left_hand_landmarks is not None and right_hand_landmarks is not None and image_width is not None:
            palm_msg = check_palm_togetherness(
                left_hand_landmarks, right_hand_landmarks, image_width, image_height
            )
            if palm_msg:
                feedback.append(palm_msg)
                correctness[15] = False
                correctness[16] = False
        elif image_width is not None and validate_landmark(landmarks[15]) and validate_landmark(landmarks[16]):
            lx, rx = landmarks[15]["x"] * image_width, landmarks[16]["x"] * image_width
            normalized_distance = abs(lx - rx) / image_width
            if normalized_distance > 1.0:  # Sanity check for unrealistic distance
                feedback.append("Invalid wrist positions detected; check input data or image width.")
                correctness[15] = False
                correctness[16] = False
            elif normalized_distance > 0.2:  # Threshold for wrist separation
                feedback.append("Wrists are too far apart, hands may not be together.")
                correctness[15] = False
                correctness[16] = False
        else:
            feedback.append("Hand landmarks or image width not detected; skipping palm closeness check.")

        # Palms position check
        left_wrist = landmarks[15]
        right_wrist = landmarks[16]
        if all(validate_landmark(lm) for lm in [left_wrist, right_wrist]) and heart_level_y is not None:
            palms_y_avg = (left_wrist["y"] + right_wrist["y"]) / 2
            palm_y_margin = 0.05  # Threshold for palm vertical position

            if palms_y_avg < heart_level_y - palm_y_margin:
                feedback.append("Lower your palms to be roughly at heart level.")
                correctness[15] = False
                correctness[16] = False
            elif palms_y_avg > heart_level_y + palm_y_margin:
                feedback.append("Raise your palms to be roughly at heart level.")
                correctness[15] = False
                correctness[16] = False

            # Check thumbs close to sternum (approx nose x)
            nose_x = landmarks[0]["x"]
            left_thumb_x = left_hand_landmarks[4]["x"] if left_hand_landmarks else None
            right_thumb_x = right_hand_landmarks[4]["x"] if right_hand_landmarks else None

            if left_thumb_x is not None and right_thumb_x is not None:
                thumb_mid_x = (left_thumb_x + right_thumb_x) / 2
                if abs(thumb_mid_x - nose_x) > 0.05:
                    feedback.append("Bring your thumbs closer to the center of your chest (sternum).")
                    correctness[15] = False
                    correctness[16] = False

            # Fingers pointing upward check
            def fingers_point_up(hand_landmarks, wrist_y):
                # fingertip indexes: 8, 12, 16, 20
                fingertips = [hand_landmarks[i]["y"] for i in [8, 12, 16, 20]]
                return all(f_tip < wrist_y for f_tip in fingertips)

            if left_hand_landmarks and not fingers_point_up(left_hand_landmarks, left_wrist["y"]):
                feedback.append("Extend your left fingers upward in a relaxed manner.")
                correctness[15] = False

            if right_hand_landmarks and not fingers_point_up(right_hand_landmarks, right_wrist["y"]):
                feedback.append("Extend your right fingers upward in a relaxed manner.")
                correctness[16] = False
        else:
            feedback.append("Palm landmarks incomplete; skipping detailed palm and finger position checks.")

        # Elbow position check (updated for relaxed elbows)
        if all(validate_landmark(lm) for lm in [landmarks[13], landmarks[14]]) and heart_level_y is not None:
            left_elbow = landmarks[13]
            right_elbow = landmarks[14]
            elbows_y_avg = (left_elbow["y"] + right_elbow["y"]) / 2
            elbow_y_margin_upper = 0.07  # Allow some margin above heart level
            elbow_y_margin_lower = 0.20  # Allow elbows up to 20% below heart level
            elbow_x_separation = 0.3  # Minimum normalized x-distance between elbows

            if elbows_y_avg > heart_level_y + elbow_y_margin_upper:
                feedback.append("Raise your elbows slightly to be near heart level.")
                correctness[13] = False
                correctness[14] = False
            elif elbows_y_avg < heart_level_y - elbow_y_margin_lower:
                feedback.append("Elbows are a bit low; try to raise them closer to heart level.")
                correctness[13] = False
                correctness[14] = False

            # Check elbow separation (ensure elbows are spread outward)
            if image_width is not None:
                elbow_x_diff = abs(left_elbow["x"] - right_elbow["x"])  # normalized [0,1]
                if elbow_x_diff < elbow_x_separation:
                    feedback.append("Spread your elbows further apart to open your chest.")
                    correctness[13] = False
                    correctness[14] = False
        else:
            feedback.append("Elbow landmarks incomplete or heart level undefined; skipping elbow position check.")

        # Gaze check
        try:
            left_eye = landmarks[2]
            right_eye = landmarks[5]
            if not all(validate_landmark(pt) for pt in (left_eye, right_eye)):
                feedback.append("Eye landmarks incomplete, skipping gaze check.")
            else:
                y_diff = abs(left_eye["y"] - right_eye["y"])
                if y_diff > 0.02:
                    correctness[2] = False
                    correctness[5] = False
                    feedback.append(f"Eyes not level (gaze may not be forward, diff={y_diff:.3f})")
        except Exception as e:
            feedback.append(f"Gaze direction check error: {e}")
            # Define key landmark indices
        key_indices = [12, 13, 14, 15, 16]

        # Mark key landmarks as incorrect if not visible
        for idx in key_indices:
            if not is_visible(landmarks[idx]):
                correctness[idx] = False

        score = calculate_score(correctness, key_indices)
        # Prepare output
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

        return feedback, keypoints_output,score
