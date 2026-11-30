from dataclasses import dataclass


@dataclass
class PipelineConfig:
    window_size: int = 30
    stride: int = 10
    confidence_threshold: float = 0.65
    num_keypoints: int = 543
    speak_output: bool = True
    debug: bool = False


@dataclass
class TranslationOutput:
    glosses: list[str]
    confidence: float
    sentence: str
    status: str
