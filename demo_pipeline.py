import argparse
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from grammar_refiner import GlossToken, refine_glosses_with_llm
from keypoint_extractor import extract_keypoints_from_source
from tts_speaker import speak_text


@dataclass
class DemoScenario:
    name: str
    keypoints: Optional[np.ndarray]
    mock_tokens: List[GlossToken]


def predict_glosses_from_keypoints(
    keypoints: Optional[np.ndarray],
    fallback_tokens: Optional[List[GlossToken]] = None,
) -> List[GlossToken]:
    """
    Placeholder for Part 2 ST-GCN inference.
    Expected `keypoints` shape when wired: (num_frames, num_joints, channels)
    such as MediaPipe Holistic keypoints.
    """
    # TODO: Replace with real ST-GCN model forward pass once dataset/weights are ready.
    return fallback_tokens or []


def run_pipeline(
    keypoints: Optional[np.ndarray],
    fallback_tokens: Optional[List[GlossToken]] = None,
    min_conf: float = 0.6,
    speak: bool = False,
) -> str:
    tokens = predict_glosses_from_keypoints(keypoints, fallback_tokens=fallback_tokens)
    sentence = refine_glosses_with_llm(tokens, min_conf=min_conf)
    if speak:
        speak_text(sentence)
    return sentence


def parse_gloss_input(raw: str, default_conf: float = 0.90) -> List[GlossToken]:
    """
    Parses user input like:
      - 'I NEED WATER' -> default confidence 0.90 each
      - 'TOMORROW:0.85, COLLEGE:0.40, GO:0.88' -> custom confidences
    """
    tokens: List[GlossToken] = []
    parts = [p.strip() for p in raw.replace(",", " ").split() if p.strip()]
    for part in parts:
        if ":" in part:
            gloss, conf_str = part.split(":", 1)
            try:
                conf = float(conf_str)
            except ValueError:
                conf = default_conf
            tokens.append(GlossToken(gloss=gloss.upper(), confidence=conf))
        else:
            tokens.append(GlossToken(gloss=part.upper(), confidence=default_conf))
    return tokens


def get_mock_scenarios() -> List[DemoScenario]:
    dummy_shape = (30, 75, 3)  # e.g., 30 frames, 75 holistic keypoints, (x, y, z)
    return [
        DemoScenario(
            name="Clear request",
            keypoints=np.zeros(dummy_shape, dtype=np.float32),
            mock_tokens=[
                GlossToken("WATER", 0.94),
                GlossToken("PLEASE", 0.90),
            ],
        ),
        DemoScenario(
            name="Mixed confidence",
            keypoints=np.zeros(dummy_shape, dtype=np.float32),
            mock_tokens=[
                GlossToken("TOMORROW", 0.87),
                GlossToken("COLLEGE", 0.42),
                GlossToken("GO", 0.89),
            ],
        ),
        DemoScenario(
            name="Unrecognized input",
            keypoints=np.zeros(dummy_shape, dtype=np.float32),
            mock_tokens=[
                GlossToken("<OOV>", 0.25),
                GlossToken("UNKNOWN", 0.18),
            ],
        ),
    ]


def run_webcam_flow(
    max_frames: int = 45,
    speak: bool = False,
    default_tokens: Optional[List[GlossToken]] = None,
) -> None:
    print(f"\n--- Webcam Capture Flow (up to {max_frames} frames, press 'q' to stop) ---")
    kp = extract_keypoints_from_source(source=0, max_frames=max_frames, show_preview=True)
    print("Live keypoints shape:", kp.shape)

    if kp.shape[0] == 0:
        print("No frames captured. Skipping refinement.")
        return

    sample_tokens = default_tokens or [
        GlossToken("HELLO", 0.92),
        GlossToken("HOW", 0.88),
        GlossToken("YOU", 0.91),
    ]
    output = run_pipeline(kp, fallback_tokens=sample_tokens, speak=speak)
    print("Sample tokens :", sample_tokens)
    print("Output        :", output)
    print("-" * 50)


def interactive_cli(speak: bool = False) -> None:
    print("\n--- Interactive Gloss Tester ---")
    print("Enter glosses (e.g. 'I NEED WATER' or 'TODAY:0.85 RAIN:0.40 HEAVY:0.82')")
    print("Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            raw = input("Glosses > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not raw:
            continue
        if raw.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break
        tokens = parse_gloss_input(raw)
        dummy_kp = np.zeros((30, 75, 3), dtype=np.float32)
        output = run_pipeline(dummy_kp, fallback_tokens=tokens, speak=speak)
        print("Tokens :", tokens)
        print("Output :", output)
        print("-" * 50)


def main() -> None:
    parser = argparse.ArgumentParser(description="SignISL-X demo pipeline")
    parser.add_argument(
        "--speak",
        action="store_true",
        help="Speak refined sentences aloud using TTS",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Capture live webcam keypoints before running pipeline",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=45,
        help="Max webcam frames to capture when --webcam is enabled",
    )
    args = parser.parse_args()

    if args.webcam:
        run_webcam_flow(max_frames=args.max_frames, speak=args.speak)
        return

    for scenario in get_mock_scenarios():
        result = run_pipeline(
            scenario.keypoints,
            fallback_tokens=scenario.mock_tokens,
            speak=args.speak,
        )
        print(f"[{scenario.name}]")
        print("  Keypoints shape:", None if scenario.keypoints is None else scenario.keypoints.shape)
        print("  Tokens         :", scenario.mock_tokens)
        print("  Output         :", result)
        print("-" * 50)

    interactive_cli(speak=args.speak)


if __name__ == "__main__":
    main()
