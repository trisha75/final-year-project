import argparse
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from grammar_refiner import GlossToken, refine_glosses_with_llm
from keypoint_extractor import extract_keypoints_from_source
from stgcn_model import DEFAULT_VOCAB, load_stgcn_model, predict_gloss_tokens
from tts_speaker import speak_text


@dataclass
class DemoScenario:
    name: str
    keypoints: Optional[np.ndarray]
    mock_tokens: List[GlossToken]


_MODEL_CACHE = {}


def _get_cached_stgcn():
    if "model" not in _MODEL_CACHE:
        model, device = load_stgcn_model(vocab=DEFAULT_VOCAB)
        _MODEL_CACHE["model"] = model
        _MODEL_CACHE["device"] = device
    return _MODEL_CACHE["model"], _MODEL_CACHE["device"]


def predict_glosses_from_keypoints(
    keypoints: Optional[np.ndarray],
    fallback_tokens: Optional[List[GlossToken]] = None,
    use_stgcn: bool = True,
) -> List[GlossToken]:
    """
    Predicts GlossTokens from `(T, 75, 3)` keypoints using ST-GCN when `keypoints`
    is provided and `use_stgcn=True`; otherwise falls back to `fallback_tokens`.
    """
    if keypoints is not None and use_stgcn:
        arr = np.asarray(keypoints, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] > 0:
            model, device = _get_cached_stgcn()
            return predict_gloss_tokens(
                arr,
                model=model,
                vocab=DEFAULT_VOCAB,
                top_k=1,
                device=device,
            )
    return fallback_tokens or []


def run_pipeline(
    keypoints: Optional[np.ndarray],
    fallback_tokens: Optional[List[GlossToken]] = None,
    min_conf: float = 0.6,
    speak: bool = False,
    use_stgcn: bool = True,
) -> str:
    tokens = predict_glosses_from_keypoints(
        keypoints,
        fallback_tokens=fallback_tokens,
        use_stgcn=use_stgcn,
    )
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
) -> None:
    print(f"\n--- Webcam Capture Flow (up to {max_frames} frames, press 'q' to stop) ---")
    kp = extract_keypoints_from_source(source=0, max_frames=max_frames, show_preview=True)
    print("Live keypoints shape:", kp.shape)

    if kp.shape[0] == 0:
        print("No frames captured. Skipping refinement.")
        return

    tokens = predict_glosses_from_keypoints(kp, use_stgcn=True)
    sentence = refine_glosses_with_llm(tokens)
    if speak:
        speak_text(sentence)
    print("ST-GCN tokens :", tokens)
    print("Output        :", sentence)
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
        output = run_pipeline(
            keypoints=None,
            fallback_tokens=tokens,
            speak=speak,
            use_stgcn=False,
        )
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
    parser.add_argument(
        "--no-stgcn",
        action="store_true",
        help="Use mock_tokens instead of ST-GCN inference for preset scenarios",
    )
    args = parser.parse_args()

    if args.webcam:
        run_webcam_flow(max_frames=args.max_frames, speak=args.speak)
        return

    for scenario in get_mock_scenarios():
        use_model = not args.no_stgcn
        result = run_pipeline(
            scenario.keypoints if use_model else None,
            fallback_tokens=scenario.mock_tokens,
            speak=args.speak,
            use_stgcn=use_model,
        )
        tokens_shown = (
            predict_glosses_from_keypoints(scenario.keypoints, use_stgcn=True)
            if use_model
            else scenario.mock_tokens
        )
        print(f"[{scenario.name}]")
        print("  Keypoints shape:", None if scenario.keypoints is None else scenario.keypoints.shape)
        print("  Tokens         :", tokens_shown)
        print("  Output         :", result)
        print("-" * 50)

    interactive_cli(speak=args.speak)


if __name__ == "__main__":
    main()
