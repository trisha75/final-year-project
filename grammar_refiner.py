import os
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


def refine_glosses_with_llm(tokens: List[GlossToken], min_conf: float = 0.6) -> str:
    if not tokens:
        return ""

    valid_glosses = [
        t.gloss.strip().upper()
        for t in tokens
        if t.gloss.strip()
        and t.gloss.strip().upper() not in {"<OOV>", "UNKNOWN"}
        and t.confidence >= min_conf
    ]

    if not valid_glosses:
        return "Could not clearly recognize the sign. Please repeat."

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return refine_glosses_rule_based(tokens, min_conf=min_conf)

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        gloss_str = ", ".join(valid_glosses)
        prompt = (
            "Convert these Indian Sign Language glosses into one short, natural English sentence. "
            "Do not add extra facts or assumptions not implied by the glosses. "
            f"Glosses: [{gloss_str}]"
        )
        response = None
        for m in ["gemini-3.8-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]:
            try:
                response = client.models.generate_content(model=m, contents=prompt)
                break
            except Exception:
                continue
        if response is None:
            return refine_glosses_rule_based(tokens, min_conf=min_conf)
        text = (response.text or "").strip()
        return text if text else refine_glosses_rule_based(tokens, min_conf=min_conf)
    except Exception:
        return refine_glosses_rule_based(tokens, min_conf=min_conf)


if __name__ == "__main__":
    samples = [
        [GlossToken("I", 0.92), GlossToken("NEED", 0.88), GlossToken("HELP", 0.95)],
        [GlossToken("TODAY", 0.85), GlossToken("RAIN", 0.40), GlossToken("HEAVY", 0.81)],
        [GlossToken("<OOV>", 0.20), GlossToken("UNKNOWN", 0.15)],
    ]
    for s in samples:
        print("Glosses:", s)
        print("Output :", refine_glosses_with_llm(s))
        print("-" * 40)
