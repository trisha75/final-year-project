from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from grammar_refiner import GlossToken, refine_glosses_with_llm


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
) -> str:
    tokens = predict_glosses_from_keypoints(keypoints, fallback_tokens=fallback_tokens)
    return refine_glosses_with_llm(tokens, min_conf=min_conf)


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


if __name__ == "__main__":
    for scenario in get_mock_scenarios():
        result = run_pipeline(scenario.keypoints, fallback_tokens=scenario.mock_tokens)
        print(f"[{scenario.name}]")
        print("  Keypoints shape:", None if scenario.keypoints is None else scenario.keypoints.shape)
        print("  Tokens         :", scenario.mock_tokens)
        print("  Output         :", result)
        print("-" * 50)
