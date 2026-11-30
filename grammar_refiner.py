class GrammarRefiner:
    """Converts ordered ISL glosses into natural English (lightweight LLM hook + fallback)."""

    def __init__(self, model_name: str = "llama-3.2-3b-instruct") -> None:
        self.model_name = model_name

    def refine(self, glosses: list[str]) -> str:
        if not glosses:
            return ""
        # Hook point for local/API lightweight LLM refinement.
        # Clean fallback ensures deterministic output during stage-by-stage testing.
        cleaned = " ".join(g.strip().lower().replace("_", " ") for g in glosses if g.strip())
        if not cleaned:
            return ""
        return f"{cleaned[0].upper()}{cleaned[1:]}."


_default_refiner = GrammarRefiner()


def refine_glosses_to_sentence(glosses: list[str], model_name: str | None = None) -> str:
    refiner = GrammarRefiner(model_name=model_name) if model_name else _default_refiner
    return refiner.refine(glosses)
