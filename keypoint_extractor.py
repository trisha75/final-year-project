from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np

POSE_LANDMARKS = 33
HAND_LANDMARKS = 21
TOTAL_KEYPOINTS = POSE_LANDMARKS + HAND_LANDMARKS + HAND_LANDMARKS  # 75


def _extract_hand(landmarks, num_points: int = HAND_LANDMARKS) -> np.ndarray:
    if landmarks is None:
        return np.zeros((num_points, 3), dtype=np.float32)
    coords = [[lm.x, lm.y, lm.z] for lm in landmarks.landmark[:num_points]]
    return np.asarray(coords, dtype=np.float32)


def _extract_pose(landmarks, num_points: int = POSE_LANDMARKS) -> np.ndarray:
    if landmarks is None:
        return np.zeros((num_points, 3), dtype=np.float32)
    coords = [[lm.x, lm.y, lm.z] for lm in landmarks.landmark[:num_points]]
    return np.asarray(coords, dtype=np.float32)


def extract_keypoints_from_source(
    source: int | str = 0,
    max_frames: Optional[int] = 60,
    show_preview: bool = True,
) -> np.ndarray:
    """
    Extracts (num_frames, 75, 3) float32 keypoints from a webcam index (e.g., 0)
    or a video file path using MediaPipe Holistic.
    Press 'q' to stop early when show_preview=True.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    frames_keypoints: List[np.ndarray] = []
    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    try:
        with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            while True:
                if max_frames is not None and len(frames_keypoints) >= max_frames:
                    break

                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb)

                pose_kp = _extract_pose(results.pose_landmarks)
                lh_kp = _extract_hand(results.left_hand_landmarks)
                rh_kp = _extract_hand(results.right_hand_landmarks)

                frame_kp = np.vstack([pose_kp, lh_kp, rh_kp])  # (75, 3)
                frames_keypoints.append(frame_kp)

                if show_preview:
                    mp_drawing.draw_landmarks(
                        bgr, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
                    )
                    mp_drawing.draw_landmarks(
                        bgr, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
                    )
                    cv2.imshow("SignISL-X Keypoint Capture (press q to stop)", bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if show_preview:
            cv2.destroyAllWindows()

    if not frames_keypoints:
        return np.zeros((0, TOTAL_KEYPOINTS, 3), dtype=np.float32)

    return np.stack(frames_keypoints, axis=0).astype(np.float32)


def save_keypoints(keypoints: np.ndarray, out_path: str) -> None:
    np.save(out_path, keypoints)


if __name__ == "__main__":
    print("Capturing up to 45 frames from webcam (press 'q' to stop early)...")
    kp: Tuple[int, int, int] = extract_keypoints_from_source(
        source=0, max_frames=45, show_preview=True
    ).shape
    print("Captured shape:", kp)
