from dataclasses import dataclass
from typing import List


@dataclass
class GlossToken:
    gloss: str
    confidence: float


def refine_glosses_rule_based(tokens: List[GlossToken], min_conf: float = 0.6) -> str:
    if not tokens:
        return ""

    valid_glosses = []
    low_conf_count = 0

    for t in tokens:
        g = t.gloss.strip().upper()
        if not g or g in {"<OOV>", "UNKNOWN"} or t.confidence < min_conf:
            low_conf_count += 1
            continue
        valid_glosses.append(g)

    if not valid_glosses:
        return "Could not clearly recognize the sign. Please repeat."

    sentence = " ".join(valid_glosses).capitalize()
    if low_conf_count > 0:
        return f"{sentence} (some signs had low confidence)"
    return f"{sentence}."


if __name__ == "__main__":
    samples = [
        [GlossToken("I", 0.92), GlossToken("NEED", 0.88), GlossToken("HELP", 0.95)],
        [GlossToken("TODAY", 0.85), GlossToken("RAIN", 0.40), GlossToken("HEAVY", 0.81)],
        [GlossToken("<OOV>", 0.20), GlossToken("UNKNOWN", 0.15)],
    ]
    for s in samples:
        print(s, "->", refine_glosses_rule_based(s))
