import time
import cv2

from capture_buffer import SlidingWindowBuffer
from config import PipelineConfig, TranslationOutput
from grammar_refiner import refine_glosses_to_sentence
from landmark_extractor import extract_normalized_keypoints
from stgcn_recognizer import predict_glosses
from tts_output import deliver_output


def run_live_webcam(cfg: PipelineConfig, speak_cooldown_sec: float = 3.0) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam open avvaledhu. Camera permission check cheyandi.")
        return

    buffer = SlidingWindowBuffer(window_size=cfg.window_size, stride=cfg.stride)
    latest_text = "Waiting for sign window..."
    latest_meta = ""
    last_spoken_text = ""
    last_spoken_time = 0.0

    print("Live webcam started with voice. Press 'q' in the video window to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            window = buffer.add_frame(frame)
            if window is not None:
                kps = extract_normalized_keypoints(window)
                glosses, conf, valid = predict_glosses(kps, threshold=cfg.confidence_threshold)

                if not valid or conf < cfg.confidence_threshold:
                    out = TranslationOutput(
                        glosses=glosses,
                        confidence=conf,
                        sentence="Uncertain Sign - Please Repeat",
                        status="UNCERTAIN_OOV",
                    )
                    latest_text = out.sentence
                    latest_meta = f"Status: {out.status} | Conf: {conf:.2f}"
                    deliver_output(out.sentence, speak=False)
                else:
                    sentence = refine_glosses_to_sentence(glosses)
                    out = TranslationOutput(
                        glosses=glosses,
                        confidence=conf,
                        sentence=sentence,
                        status="OK",
                    )
                    latest_text = out.sentence
                    latest_meta = f"Glosses: {' '.join(glosses)} | Conf: {conf:.2f}"
                    now = time.monotonic()
                    should_speak = cfg.speak_output and (
                        sentence != last_spoken_text or (now - last_spoken_time) >= speak_cooldown_sec
                    )
                    deliver_output(out.sentence, speak=should_speak)
                    if should_speak:
                        last_spoken_text = sentence
                        last_spoken_time = now

            display = frame.copy()
            cv2.putText(
                display,
                latest_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            if latest_meta:
                cv2.putText(
                    display,
                    latest_meta,
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )
            cv2.imshow("SignISL-X Live", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_live_webcam(PipelineConfig(speak_output=True))
