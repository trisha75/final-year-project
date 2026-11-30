import numpy as np

from capture_buffer import SlidingWindowBuffer
from config import PipelineConfig, TranslationOutput
from grammar_refiner import refine_glosses_to_sentence
from landmark_extractor import extract_normalized_keypoints
from stgcn_recognizer import predict_glosses
from tts_output import deliver_output


def run_on_frames(frames, cfg: PipelineConfig) -> None:
    buffer = SlidingWindowBuffer(window_size=cfg.window_size, stride=cfg.stride)

    for frame in frames:
        window = buffer.add_frame(frame)
        if window is None:
            continue

        kps = extract_normalized_keypoints(window)
        glosses, conf, valid = predict_glosses(kps, threshold=cfg.confidence_threshold)

        if not valid or conf < cfg.confidence_threshold:
            out = TranslationOutput(
                glosses=glosses,
                confidence=conf,
                sentence="Uncertain Sign - Please Repeat",
                status="UNCERTAIN_OOV",
            )
            deliver_output(out.sentence, speak=False)
            continue

        sentence = refine_glosses_to_sentence(glosses)
        out = TranslationOutput(
            glosses=glosses,
            confidence=conf,
            sentence=sentence,
            status="OK",
        )
        deliver_output(out.sentence, speak=cfg.speak_output)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sample_frames = [rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8) for _ in range(35)]
    run_on_frames(sample_frames, PipelineConfig())
