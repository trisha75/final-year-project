# SignISL-X Prototype Handoff

## Working Prototype Modules
- config.py: window_size=30, stride=10, confidence_threshold=0.65, num_keypoints=543, speak_output=True.
- capture_buffer.py: SlidingWindowBuffer for real-time webcam frame streams.
- landmark_extractor.py: MediaPipe Holistic (543 3D keypoints) + shoulder normalization.
- stgcn_recognizer.py: Prototype recognizer + OOV/confidence gate (TODO hook for trained ST-GCN weights).
- grammar_refiner.py: Gloss-to-sentence refiner (TODO hook for lightweight LLM).
- tts_output.py: Non-blocking macOS say speech output + console display.
- main_pipeline.py & live_demo.py: Pipeline runner and live webcam demo (press 'q' to quit).

## Setup on Apple Silicon (macOS)
1. cd ~/Desktop/signISL_X
2. python3.12 -m venv .venv
3. source .venv/bin/activate
4. pip install numpy==1.26.4 opencv-python==4.11.0.86 mediapipe==0.10.21
5. python live_demo.py

## Next Steps for Teammates
1. Train ST-GCN on ISL keypoint sequences (T, 543, 3) and load checkpoint in stgcn_recognizer.py.
2. Connect lightweight LLM in grammar_refiner.py.
3. Evaluate latency and unseen-signer accuracy.
