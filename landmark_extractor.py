import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic


def _landmarks_to_array(landmarks, count: int) -> np.ndarray:
    arr = np.zeros((count, 3), dtype=np.float32)
    if landmarks is None:
        return arr
    for idx, lm in enumerate(landmarks.landmark[:count]):
        arr[idx] = [lm.x, lm.y, lm.z]
    return arr


def normalize_keypoints(keypoints: np.ndarray) -> np.ndarray:
    norm = keypoints.astype(np.float32).copy()
    if norm.shape[0] == 0:
        return norm
    left_shoulder = norm[:, 11, :2]
    right_shoulder = norm[:, 12, :2]
    mid_shoulder = (left_shoulder + right_shoulder) / 2.0
    shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder, axis=1, keepdims=True)
    scale = np.where(shoulder_dist < 1e-4, 1.0, shoulder_dist)
    norm[:, :, :2] = (norm[:, :, :2] - mid_shoulder[:, None, :]) / scale[:, None, :]
    return norm


def extract_normalized_keypoints(frames: list[np.ndarray]) -> np.ndarray:
    seq = []
    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False,
    ) as holistic:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)
            pose = _landmarks_to_array(res.pose_landmarks, 33)
            face = _landmarks_to_array(res.face_landmarks, 468)
            lh = _landmarks_to_array(res.left_hand_landmarks, 21)
            rh = _landmarks_to_array(res.right_hand_landmarks, 21)
            seq.append(np.vstack([pose, face, lh, rh]))
    keypoints_arr = np.stack(seq, axis=0) if seq else np.zeros((0, 543, 3), dtype=np.float32)
    return normalize_keypoints(keypoints_arr)
