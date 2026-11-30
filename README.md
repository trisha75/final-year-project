# SignISL-X

Real-time Indian Sign Language (ISL) recognition, gloss-to-sentence grammar refinement, and voice output prototype.

## Architecture

Webcam / Sliding Window Buffer -> Landmark Extractor (MediaPipe Holistic) -> Sign Recognizer (ST-GCN) -> Confidence & OOV Check -> Grammar Refiner (LLM) -> Speech Synthesizer (macOS say / TTS) & On-Screen Output

## Setup (macOS / Apple Silicon)

- `python3 -m venv .venv`
- `source .venv/bin/activate`
- `pip install -r requirements.txt`

## Running the Prototype

- Pipeline test: `python main_pipeline.py`
- Live webcam demo (press `q` in the video window to quit): `python live_demo.py`

## Team Handoff

See `HANDOFF.md` for module structure, model checkpoint integration hooks, and pending tasks (ST-GCN training and LLM grammar integration).
