import math
import numpy as np
from utility import calculate_score
from utility import is_visible


class MountainPoseEvaluator:
    LANDMARK_NAMES = {
        0: "nose",
        11: "left_shoulder",
        12: "right_shoulder",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
    }

    def calculate_shoulder_alignment_angle(self, left_shoulder, right_shoulder):
        dx = right_shoulder['x'] - left_shoulder['x']
        dy = right_shoulder['y'] - left_shoulder['y']
        angle_rad = math.atan2(dy, dx)
        angle_deg = abs(math.degrees(angle_rad))
        if angle_deg > 90:
            angle_deg = 180 - angle_deg
        return angle_deg

    def calculate_angle(self, a, b, c):
        ba = np.array([a['x'] - b['x'], a['y'] - b['y']])
        bc = np.array([c['x'] - b['x'], c['y'] - b['y']])
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        cosine_angle = max(min(cosine_angle, 1.0), -1.0)
        angle = math.degrees(math.acos(cosine_angle))
        return angle

    def analyze_posture(self, landmarks, image_height):
        feedback = []
        correctness = {i: True for i in range(len(landmarks))}

        if len(landmarks) < 29:
            feedback.append("Insufficient keypoints detected.")
            return feedback, []

        # Key landmarks
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        left_knee = landmarks[25]
        right_knee = landmarks[26]
        left_ankle = landmarks[27]
        right_ankle = landmarks[28]
        nose = landmarks[0]

        # Define key landmark indices
        key_indices = [0, 11, 12, 23, 24, 25, 26, 27, 28]

        # Mark key landmarks as incorrect if not visible
        for idx in key_indices:
            if not is_visible(landmarks[idx]):
                correctness[idx] = False

        # Shoulder alignment
        angle_shoulders = self.calculate_shoulder_alignment_angle(left_shoulder, right_shoulder)
        if angle_shoulders > 4:
            feedback.append("Adjust your shoulders for better alignment.")
            correctness[11] = False
            correctness[12] = False

        # Knees and ankles visibility check
        knees_visible = all(0 <= kp['x'] <= 1 and 0 <= kp['y'] <= 1 for kp in [left_knee, right_knee, left_ankle, right_ankle])

        if knees_visible:
            if abs(left_knee['y'] - right_knee['y']) > 0.05:
                feedback.append("Try to keep both knees aligned.")
                correctness[25] = False
                correctness[26] = False

            left_knee_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = self.calculate_angle(right_hip, right_knee, right_ankle)

            if left_knee_angle < 160:
                feedback.append("Straighten your left knee.")
                correctness[25] = False
            if right_knee_angle < 160:
                feedback.append("Straighten your right knee.")
                correctness[26] = False

            torso_angle = self.calculate_angle(left_knee, left_hip, left_shoulder)
            if torso_angle < 155:
                feedback.append("Straighten your back for better posture.")
                correctness[11] = False
                correctness[23] = False
                correctness[25] = False

            ankle_horizontal_distance = abs(left_ankle['x'] - right_ankle['x'])
            if ankle_horizontal_distance > 0.07:
                feedback.append("Bring your feet closer together.")
                correctness[27] = False
                correctness[28] = False

            if abs(left_hip['x'] - left_ankle['x']) > 0.05:
                feedback.append("Align your hips vertically over your ankles.")
                correctness[23] = False
            if abs(right_hip['x'] - right_ankle['x']) > 0.05:
                feedback.append("Align your hips vertically over your ankles.")
                correctness[24] = False

            min_hip_x = min(left_hip['x'], right_hip['x'])
            max_hip_x = max(left_hip['x'], right_hip['x'])
            if not (min_hip_x <= nose['x'] <= max_hip_x):
                feedback.append("Keep your head aligned over your hips.")
                correctness[0] = False
        else:
            feedback.append("Knees or ankles not visible, skipping knee and foot posture checks.")

        if not feedback:
            feedback.append("Good posture! Keep it up.")

        score = calculate_score(correctness, key_indices)
        keypoints = []
        for i, lm in enumerate(landmarks):
            part = self.LANDMARK_NAMES.get(i, f"part_{i}")
            keypoints.append({
                "x": lm['x'],
                "y": lm['y'],
                "part": part,
                "correct": correctness.get(i, True)
            })

        return feedback, keypoints, score