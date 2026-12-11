# PROJECT MASTER PLAN

# Adaptive Gesture-Based Gaming

## 1. Project Identity

Full Title:
Real-Time Personalized Dynamic Hand Gesture Recognition Using Deep Learning for 3D Adventure Games.

Project Type: Graduation Project / Final Year Artificial Intelligence Engineering.

Student Level: Fifth-Year Artificial Intelligence.

Team: Individual project.

Operating System: Windows 11.

Hardware: PC + Webcam + NVIDIA GPU.

Programming Level: Intermediate Python.

Project Domain:
- Artificial Intelligence
- Computer Vision
- Deep Learning
- Human-Computer Interaction
- Video Game Development

## 2. Project Vision

Build an intelligent 3D Adventure/Action game controlled entirely through hand gestures captured by a standard webcam.

The main AI system must recognize static and dynamic hand gestures in real time, understand their temporal movement patterns, and personalize its recognition behavior for each player.

The project is NOT simply a game using predefined hand gestures. Its primary research objective is to develop and evaluate a personalized dynamic gesture recognition model that can adapt to new users using a small number of calibration examples.

The game is the real-world application and demonstration platform for the AI model.

## 3. Main Research Problem

Traditional gesture recognition systems may struggle with:
- Different hand sizes and shapes.
- Different gesture execution speeds.
- Different camera distances and orientations.
- Similar-looking gestures.
- Lighting variations.
- False gesture activations.
- Real-time latency constraints.
- Generalization to unseen users.

Proposed solution:
A spatial-temporal deep learning model with a lightweight user personalization mechanism, confidence estimation, and temporal action stabilization.

## 4. Research Questions

RQ1: Does combining spatial hand features and temporal modeling improve dynamic gesture recognition compared with static feature-based methods?

RQ2: Can lightweight personalization improve recognition performance for previously unseen users using only a few calibration samples?

RQ3: How does personalization affect recognition accuracy, false activation rate, and inference latency?

RQ4: Can the proposed system operate in real time when integrated into a 3D game?

## 5. Proposed AI Model

Temporary model name: APT-GestureNet
(Adaptive Personalized Temporal Gesture Network).

This is a proposed architecture and research hypothesis, not a claim of globally novel architecture. Novelty must be established through literature review and experiments.

Architecture:

Input:
A sequence of hand landmark features, initially 30 frames per sequence.

Spatial Feature Encoder:
MLP layers + ReLU + normalization.

Temporal Feature Encoder:
GRU + Temporal Attention.

Personalization Module:
Lightweight user-specific adapter or Few-Shot Learning.

Output:
- Gesture classification.
- Prediction confidence.
- Optional neutral/no-gesture detection.

Possible research alternatives:
- Prototypical Networks for few-shot adaptation.
- Lightweight adapter fine-tuning.
- User-specific normalization.
- Calibration-based threshold adaptation.

Recommended first implementation:
MLP spatial encoder + GRU + attention + lightweight adapter.

## 6. Computer Vision Pipeline

Webcam
→ OpenCV frame capture
→ MediaPipe Hand Landmarker
→ 21 landmarks per hand
→ Image and World coordinates
→ Feature engineering
→ Sequence generation
→ AI model
→ Gesture prediction.

Each hand has 21 landmarks, each containing x, y, z coordinates.

21 × 3 = 63 image features per hand.
21 × 3 = 63 world features per hand.

Potential features:
- Normalized coordinates.
- Joint angles.
- Finger distances.
- Wrist movement.
- Velocity and acceleration.
- Temporal trajectories.

Both image landmarks and world landmarks should initially be retained for experiments.

## 7. Proposed System Architecture

Layer 1: Input Layer
- PC Webcam.
- OpenCV.
- Frame capture.

Layer 2: Hand Tracking Layer
- MediaPipe Hand Landmarker.
- 21 hand landmarks.
- Handedness detection.
- Image coordinates.
- World coordinates.

Layer 3: Preprocessing Layer
- Coordinate normalization.
- Scale normalization.
- Angle extraction.
- Distance extraction.
- Velocity and acceleration.
- Temporal windowing.
- Sequence padding/resampling.

Layer 4: AI Recognition Layer
- Spatial encoder.
- GRU temporal encoder.
- Temporal attention.
- Gesture classifier.
- Confidence estimation.

Layer 5: Personalization Layer
- Player calibration.
- Few-shot samples.
- Lightweight adapter.
- User-specific thresholds.
- Controlled model updates.

Layer 6: Action Control Layer
- Gesture-to-action mapping.
- Confidence threshold.
- Temporal smoothing.
- Debouncing.
- Cooldown.
- Neutral-state handling.

Layer 7: Communication Layer
- Python inference server.
- WebSocket communication.
- JSON messages.
- Unity client.

Layer 8: Game Layer
- Unity 3D.
- Player movement.
- Jump.
- Attack.
- Shield.
- Magic powers.
- Object interaction.
- Enemies and obstacles.

Layer 9: Evaluation Layer
- Classification metrics.
- Latency.
- FPS.
- False activations.
- Personalization improvement.
- User experience.

## 8. Technology Stack

Python 3.11.
OpenCV.
MediaPipe Tasks Hand Landmarker.
NumPy.
Pandas.
PyTorch.
Scikit-learn.
Matplotlib.
Unity 3D.
C#.
WebSocket.

Hardware acceleration:
NVIDIA GPU via compatible PyTorch CUDA installation.

MediaPipe hand tracking may initially run on CPU. GPU is mainly intended for training and model experiments.

## 9. Gesture Classes

Initial proposed classes:

1. OPEN_PALM — Pause / Shield.
2. FIST — Attack.
3. THUMB_UP — Special Power.
4. PEACE_SIGN — Interaction.
5. SWIPE_LEFT — Move Left.
6. SWIPE_RIGHT — Move Right.
7. SWIPE_UP — Jump.
8. SWIPE_DOWN — Crouch.
9. CIRCULAR_MOTION — Magic Attack.
10. PINCH — Grab Object.
11. NEUTRAL — No action.

Static and dynamic gestures must be treated separately during data collection and evaluation.

## 10. Dataset Plan

Create a custom dataset named:
AdaptiveGamingGestures Dataset.

Initial collection target:
- 30 participants.
- 10 gesture classes.
- 20 repetitions per class per participant.
- Approximately 6,000 labeled gesture sequences.
- Additional neutral/no-gesture recordings.

Record under varied:
- Lighting conditions.
- Camera distances.
- Hand orientations.
- Gesture speeds.

Metadata:
- participant_id
- session_id
- recording_id
- gesture_label
- timestamp
- lighting_condition
- camera_distance
- execution_speed
- hand_side

Store landmark sequences, not only raw video.

Use public datasets for supplementary experiments:
- 20BN-Jester.
- EgoGesture.
- HaGRID.

Check licenses and dataset compatibility before use.

## 11. Dataset Split

Avoid random frame-level train/test splitting.

Use subject-independent evaluation:
- Training: approximately 70% participants.
- Validation: approximately 15%.
- Testing: approximately 15%.

Additionally consider:
- Leave-One-Subject-Out.
- Cross-subject validation.
- Personalization on unseen test users.

In personalization experiments, the base model must not have seen the test participant during pretraining. Calibration examples are then introduced according to the experimental protocol.

## 12. Baseline Models

Compare:
1. Random Forest.
2. MLP.
3. LSTM.
4. GRU.
5. CNN + GRU.
6. Proposed APT-GestureNet.

Research experiments:
E1: Baseline model comparison.
E2: Effect of temporal attention.
E3: Effect of personalization.
E4: Calibration with 1, 3, 5, 10 examples per gesture.
E5: Robustness to lighting, distance, and speed.
E6: Real-time inference and game integration.

## 13. Evaluation Metrics

Classification:
- Accuracy.
- Precision.
- Recall.
- Macro F1.
- Confusion Matrix.

Real-time:
- Inference latency.
- End-to-end latency.
- FPS.
- CPU and RAM usage.

Personalization:
- Macro F1 improvement.
- Number of calibration samples.
- Calibration duration.
- Performance on unseen users.

Gameplay:
- False activations per minute.
- Missed gesture rate.
- Action stability.
- User satisfaction.

Do not invent or assume experimental results. All reported metrics must come from actual experiments.

## 14. Game Concept

Temporary game title:
Mystic Quest: The Gesture Awakening.

Genre:
3D Fantasy Adventure / Action.

Engine:
Unity.

Game levels:
Level 1: Training Arena.
Level 2: Forest of Shadows.
Level 3: Ancient Temple.
Level 4: Final Boss.

Gesture mapping:
- Swipe Left: Move left.
- Swipe Right: Move right.
- Swipe Up: Jump.
- Fist: Melee attack.
- Open Palm: Shield.
- Circular Motion: Magic spell.
- Pinch: Grab objects.
- Peace Sign: Interact.

Keep the game small and polished. The AI research is the main priority.

## 15. Python-Unity Integration

Recommended communication:
WebSocket.

Python:
- Webcam processing.
- Landmark extraction.
- Preprocessing.
- Model inference.
- Personalization.
- Gesture stabilization.

Unity:
- Receive JSON commands.
- Map gestures to actions.
- Trigger animations.
- Control character and game logic.

Example message:
{
  "gesture": "SWIPE_RIGHT",
  "confidence": 0.96,
  "player_id": "P001",
  "timestamp": 1765450000
}

Use confidence thresholds, temporal smoothing, and cooldowns to avoid repeated actions.

## 16. Project Folder Structure

Adaptive-Gesture-Gaming/
|
|-- dataset/
|   |-- raw/
|   |-- processed/
|   |-- recordings/
|   |-- metadata/
|
|-- models/
|   |-- mediapipe/
|   |-- checkpoints/
|
|-- src/
|   |-- hand_tracking/
|   |-- preprocessing/
|   |-- models/
|   |-- personalization/
|   |-- training/
|   |-- communication/
|   |-- evaluation/
|
|-- unity_game/
|   |-- Assets/
|   |-- Scripts/
|
|-- outputs/
|   |-- metrics/
|   |-- graphs/
|   |-- logs/
|
|-- configs/
|-- requirements.txt
|-- README.md

## 17. Development Roadmap (14 Weeks)

Weeks 1-2:
Literature review, research questions, system requirements.

Weeks 3-4:
Dataset collection system, webcam, MediaPipe, landmark extraction, custom dataset.

Weeks 5-6:
Preprocessing, sequence generation, baseline models (RF, MLP, LSTM, GRU).

Weeks 7-8:
APT-GestureNet, attention, personalization, ablation experiments.

Weeks 9-10:
Unity 3D game development.

Week 11:
Python-Unity WebSocket integration.

Week 12:
Experiments, testing, performance evaluation.

Weeks 13-14:
Scientific report, results, demo, final presentation.

## 18. Final Deliverables

1. Custom hand gesture dataset.
2. Complete computer vision pipeline.
3. Trained baseline models.
4. Proposed personalized AI model.
5. Evaluation and comparison results.
6. Working Unity 3D game.
7. Real-time Python-Unity integration.
8. Scientific report.
9. Final presentation and demo.

## 19. Current Implementation Status (Updated: 2026-12-11)

### Phase 1: Environment and Hand Tracking — VALIDATED

Environment:
- Operating system: Windows 11.
- Python: 3.11.
- IDE: VS Code.
- Hardware: PC, webcam, NVIDIA GPU.
- Project mode: Individual project.

Confirmed by the student on 2026-12-11:
- Webcam capture works.
- MediaPipe detects and displays all 21 hand landmarks.
- CSV export succeeds.
- Reported tracking performance: approximately 28–30 FPS.
- No additional errors or notes were reported in the verification response.

Implementation details from the original project setup:
- Main tracking file: `src/hand_tracking/webcam_tracking.py`.
- MediaPipe Tasks Hand Landmarker in VIDEO mode.
- Up to two hands supported by the initial tracking script.
- Image landmarks: 21 × 3 = 63 features per hand.
- World landmarks: 21 × 3 = 63 features per hand.
- Initial tracking CSV: 131 columns, including frame and hand metadata.

Important data distinction:
- The existing tracking CSV contains one row per detected hand per frame.
- It is a tracking/debugging export, not yet the final labeled gesture-sequence dataset.
- Phase 2 must save complete, labeled temporal sequences with explicit sequence boundaries and participant/session metadata.

Validation boundary:
- The student's confirmation establishes that webcam tracking, 21-landmark display, CSV export, and the reported 28–30 FPS work.
- The exact CSV schema/column count has not yet been independently inspected in this conversation.
- Do not claim that Phase 2 directories, GUI, Pillow installation, sequence recording, or NPZ export have been implemented.

### Phase 2: Intelligent Gesture Dataset Collection System — DESIGN SELECTED, IMPLEMENTATION NOT STARTED

Selected interface:
- GUI using Tkinter.
- Live camera preview using OpenCV.
- MediaPipe Tasks Hand Landmarker for landmark extraction.
- Pillow for displaying camera frames in Tkinter.
- NumPy for sequence arrays.
- Pandas for CSV export.
- JSON for recording metadata.
- NPZ for compact sequence storage.

Proposed modular files:
- `src/data_collection/__init__.py`
- `src/data_collection/collector.py`
- `src/data_collection/recorder.py`
- `src/data_collection/data_manager.py`
- `src/data_collection/gui.py`

Planned GUI features:
- Participant ID and Session ID.
- Gesture label selection.
- Recording countdown.
- Start/stop recording.
- Repetition counter and progress.
- Neutral/no-gesture recordings.
- Live preview, FPS, and detected-hand status.
- CSV, NPZ, and JSON export.

Initial collection design:
- 10 gesture classes: OPEN_PALM, FIST, THUMB_UP, PEACE_SIGN, SWIPE_LEFT, SWIPE_RIGHT, SWIPE_UP, SWIPE_DOWN, CIRCULAR_MOTION, PINCH.
- NEUTRAL recordings as background/no-action examples.
- Initial target: 20 repetitions per gesture per participant, subject to pilot testing.
- Initial sequence target: 30 frames per sample.
- Start with one hand for the collection workflow; retain compatibility with the existing tracker where practical.
- For a single hand, concatenating 63 image and 63 world features gives 126 features per frame, so a nominal sequence shape is `(30, 126)` when both feature sets are present.
- Validate frame timing, missing-hand behavior, and sequence quality in a pilot before scaling collection.

Current Phase 2 progress:
- GUI approach selected by the student.
- Architecture and initial file responsibilities proposed.
- No Phase 2 code has been written or tested yet.
- Pillow installation and directory creation have been suggested but are not confirmed complete.
- Existing `webcam_tracking.py` has not yet been inspected for refactoring/reuse.

## 20. Immediate Next Steps (Updated: 2026-12-11)

Continue in this order. Do not skip validation gates.

### Step 1 — Preserve the validated Phase 1 state
- Save the current working code and project state in Git.
- Update this master plan and add a dated session log.
- Do not commit generated datasets, model weights, secrets, or large temporary files unless intentionally versioned.

### Step 2 — Inspect and reuse the existing tracker
- Obtain and review `src/hand_tracking/webcam_tracking.py`.
- Confirm MediaPipe initialization, frame capture, timestamp handling, landmark extraction, handedness, and camera cleanup.
- Refactor reusable tracking logic only after inspecting the actual code.
- Avoid duplicating a working MediaPipe pipeline unnecessarily.

### Step 3 — Prepare Phase 2 environment and package
- Create `src/data_collection/` and its `__init__.py`.
- Install/verify Pillow in the active Python 3.11 environment.
- Verify imports for OpenCV, MediaPipe, NumPy, Pandas, and Pillow.
- Confirm the existing MediaPipe model asset path.

### Step 4 — Implement Phase 2 modules incrementally
1. `collector.py`: camera and landmark acquisition.
2. `recorder.py`: countdown, sequence boundaries, fixed-length capture, repetition state.
3. `data_manager.py`: NPZ, CSV, and JSON metadata export.
4. `gui.py`: Tkinter interface and live preview.

Test each module before integrating the next.

### Step 5 — Pilot the collection workflow
- Test with one participant and a small number of samples first.
- Check sequence shapes, timestamps, labels, participant/session identifiers, and missing-hand handling.
- Confirm static and dynamic gestures are recorded as complete temporal sequences.
- Confirm neutral/no-gesture data is captured separately.
- Only then scale toward the planned 30 participants and 20 repetitions per gesture.

### Step 6 — Build preprocessing pipeline
- Landmark normalization.
- Feature engineering.
- Temporal segmentation and resampling.
- Subject-independent train/validation/test splits.

### Step 7 — Train baseline models
- Random Forest, MLP, LSTM, and GRU.
- Compare using subject-independent evaluation.

### Step 8 — Develop APT-GestureNet and personalization
- Spatial encoder, GRU, temporal attention, confidence estimation.
- Evaluate few-shot calibration and ablation experiments.

### Step 9 — Build Unity game and integrate AI
- Start Unity development only after the gesture recognition pipeline is validated.
- Integrate using Python–Unity WebSocket communication.

### Step 10 — Scientific evaluation and reporting
- Classification, personalization, robustness, latency, FPS, false activations, and user experience.
- Report only measured experimental results.

## 21. Instructions for the New ChatGPT Conversation

Act as an experienced AI research supervisor, Computer Vision engineer, Deep Learning developer, and Unity integration engineer.

Guide the student step by step, explaining the reasoning behind technical decisions.

Important rules:
- Do not skip implementation steps.
- Provide complete working code when requested.
- Keep the code modular and maintainable.
- Explain every important function.
- Use Windows 11 PowerShell commands.
- Assume intermediate Python knowledge.
- Do not invent research results.
- Distinguish proposed research hypotheses from validated contributions.
- Prioritize scientific rigor and subject-independent evaluation.
- Avoid unnecessary complexity.
- Do not start Unity development before validating the gesture recognition pipeline.
- Maintain continuity with the project architecture and current implementation status.

Current continuity state (as of 2026-12-11):
- Phase 1 has been confirmed by the student: webcam works, all 21 landmarks appear, CSV export works, and reported performance is approximately 28–30 FPS.
- The student selected a Tkinter GUI for Phase 2.
- Next action: preserve the current project state in GitHub, then inspect `src/hand_tracking/webcam_tracking.py` before implementing the Phase 2 collection modules.
- Do not ask the student to repeat Phase 1 checks unless a new issue appears.

The long-term goal is a complete, reproducible AI graduation project with a real-time personalized dynamic gesture recognition system integrated into a 3D adventure game.


## 22. Session Progress Log

### 2026-12-11 — Phase 1 validation and Phase 2 design
Completed/confirmed:
- Student confirmed webcam tracking works.
- Student confirmed 21 hand landmarks are displayed.
- Student confirmed CSV export works.
- Student reported approximately 28–30 FPS.
- Student selected a GUI-based data collection system using Tkinter.

Designed but not implemented:
- Phase 2 architecture and module responsibilities.
- Proposed package: `src/data_collection/`.
- Proposed modules: `collector.py`, `recorder.py`, `data_manager.py`, and `gui.py`.
- Proposed export formats: NPZ, CSV, and JSON metadata.
- Initial sequence target: 30 frames; one-hand feature vector target: 126 values/frame when image and world landmarks are concatenated.

Next session:
1. Commit the validated current project state and updated documentation to GitHub.
2. Inspect the existing `webcam_tracking.py`.
3. Prepare and verify the Phase 2 environment.
4. Implement and test `collector.py` first.

Status discipline:
- Distinguish confirmed implementation from design proposals.
- Do not mark a task complete until it has been implemented and tested.
- Do not report experimental results before running the experiments.
