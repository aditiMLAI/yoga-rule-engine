from fastapi import APIRouter, Query
from pydantic import BaseModel
import time
import logging
from typing import List, Dict, Tuple, Optional
from mountain_pose import MountainPoseEvaluator
from tree_pose import TreePoseEvaluator
from namaste_pose import NamastePoseEvaluator
from navasana_pose import NavasanaPoseEvaluator
from ardhamatsyendrasana_pose import ArdhaMatsyendrasanaPoseEvaluator
router = APIRouter()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("YogaTrainerBackend")


from pydantic import BaseModel
from typing import List, Optional, Any

class PoseInput(BaseModel):
    landmarks: List[dict]
    image_height: int
    image_width: Optional[int] = None
    left_hand_landmarks: Optional[Any] = None
    right_hand_landmarks: Optional[Any] = None

def get_pose_evaluator(pose_name: str):
    pose_name = pose_name.lower()
    if pose_name == "mountain_pose":
        return MountainPoseEvaluator()
    elif pose_name == "tree_pose":
        return TreePoseEvaluator()
    elif pose_name == "namaste_pose":
        return NamastePoseEvaluator()
    elif pose_name == "ardhamatsyendrasana_pose":
        return ArdhaMatsyendrasanaPoseEvaluator()
    elif pose_name == "navasana_pose":
        return NavasanaPoseEvaluator()
    else:
        return None


@router.post("/check_posture")
async def check_posture(pose_input: PoseInput, pose_name: str = Query(...)):
    start_time = time.time()
    evaluator = get_pose_evaluator(pose_name)
    if evaluator is None:
        return {"feedback": [f"Pose '{pose_name}' not supported."], "keypoints": []}

    kwargs = {}
    if pose_name == "namaste_pose":
        kwargs = {
            "image_width": pose_input.image_width,
            "left_hand_landmarks": pose_input.left_hand_landmarks,
            "right_hand_landmarks": pose_input.right_hand_landmarks
        }

    feedback, keypoints, score = evaluator.analyze_posture(
        pose_input.landmarks,
        pose_input.image_height,
        **kwargs
    )

    logger.info(f"Feedback for {pose_name}: {feedback}")
    logger.info(f"Keypoints for {pose_name}: {keypoints}")
    end_time = time.time()
    logger.info(f"Processing time for {pose_name}: {round(end_time - start_time, 3)} seconds")
    return {"feedback": feedback, "keypoints": keypoints, "score": score}
