import cv2

from capture_buffer import SlidingWindowBuffer
from config import PipelineConfig
from landmark_extractor import extract_normalized_keypoints


def run_webcam_check(max_frames: int = 40) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam open avvaledhu. System Settings > Privacy & Security > Camera lo Terminal/VS Code ki allow cheyandi.")
        return

    cfg = PipelineConfig()
    buf = SlidingWindowBuffer(window_size=cfg.window_size, stride=cfg.stride)
    count = 0

    try:
        while count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            window = buf.add_frame(frame)
            if window is not None:
                kps = extract_normalized_keypoints(window)
                print(f"Window ready! Keypoints shape: {kps.shape}, dtype: {kps.dtype}")
    finally:
        cap.release()


if __name__ == "__main__":
    run_webcam_check()
