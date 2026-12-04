# BabyGuard AI

## Real-Time Baby Safety Monitoring System Using Pretrained Deep Learning Models

**Project Domain:** Artificial Intelligence, Machine Learning, and Computer Vision  
**Programming Language:** Python  
**Development Environment:** Google Colab / Visual Studio Code  
**Deep Learning Framework:** TensorFlow  
**Pretrained Object Detection Model:** SSD MobileNet V2 (`https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2`)  
**Object Detection Source:** TensorFlow Hub  
**Facial Landmark Detection:** MediaPipe Face Landmarker (`models/face_landmarker.task`)  
**Hand Detection:** MediaPipe Hand Landmarker (`models/hand_landmarker.task`)  
**Image Processing:** OpenCV  
**Object Tracking:** Centroid Tracker  
**Alert Generation:** gTTS (Google Text-to-Speech)  
**Dashboard:** Streamlit (`dashboard/app.py`)  

---

## 1. Project Overview

BabyGuard AI is an artificial intelligence-based baby safety monitoring prototype designed to identify objects in a baby's surrounding environment and estimate their proximity to the baby's mouth.

The system integrates:
- **SSD MobileNet V2** (TensorFlow Hub) for pretrained COCO object detection
- **MediaPipe Face Landmarker** for face and mouth region localization
- **MediaPipe Hand Landmarker** for 21-point hand and fingertip detection
- **OpenCV** for image/video frame processing and visual annotations
- **Centroid Tracker** for assigning and maintaining object IDs across consecutive frames
- **Rule-Based Risk Assessment** to evaluate object categories and image-space pixel proximity to the mouth
- **Alert Manager + gTTS** for cooldown-controlled warning messages and spoken voice alerts
- **Streamlit Dashboard** for interactive real-time monitoring, multi-mode camera access, analytics charts, and alert logs

The primary goal is to develop an assistive AI monitoring prototype that provides additional visual and audio notifications to parents and caregivers.

---

## 2. Problem Statement

Babies naturally explore their surroundings by touching objects and bringing them close to or into their mouths. Certain household items and improperly prepared foods can create safety risks. While continuous adult supervision is essential, caregivers may not immediately notice every object near the infant.

BabyGuard AI provides an experimental computer-vision monitoring layer that detects supported objects, estimates the mouth region, tracks objects across frames, and generates visual and voice warnings when objects appear within a configurable pixel radius of the mouth.

---

## 3. Project Objectives

1. Develop a real-time baby environment monitoring prototype.
2. Detect objects using pretrained **SSD MobileNet V2**.
3. Identify facial landmarks and estimate the mouth region using **MediaPipe Face Landmarker**.
4. Detect hands and fingertips using **MediaPipe Hand Landmarker**.
5. Track detected objects across frames using a **Centroid Tracker**.
6. Estimate object-to-mouth distance in image coordinates.
7. Categorize detections using a rule-based risk assessment system.
8. Generate warning messages for configured proximity and risk conditions.
9. Provide spoken voice notifications using **gTTS**.
10. Present live camera feeds, uploads, risk telemetry, system logs, and analytics through a **Streamlit** dashboard.

---

## 4. Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow & `tf-keras` | Deep learning runtime |
| TensorFlow Hub | Loading pretrained SSD MobileNet V2 |
| SSD MobileNet V2 | Pretrained COCO object detection |
| MediaPipe | Face, mouth, and 21-point hand landmark detection |
| OpenCV (`opencv-python-headless`) | Image/video processing and bounding-box overlays |
| NumPy & Pandas | Numerical computation and tabular telemetry |
| Altair | Interactive alert frequency and proximity history charts |
| Centroid Tracker | Euclidean object tracking across frames |
| gTTS | Google Text-to-Speech MP3 voice alerts |
| Streamlit & `streamlit-webrtc` | Interactive web dashboard and live browser WebRTC streaming |
| PyAV (`av`) | WebRTC audio/video frame conversion |

---

## 5. System Architecture

The project follows an 8-stage modular computer-vision pipeline:

```text
Input Image / Live Camera
   ├──▶ 1. Object Detection (SSD MobileNet V2)
   ├──▶ 2. Face & Mouth Detection (MediaPipe Face Landmarker)
   ├──▶ 3. Hand Detection (MediaPipe Hand Landmarker)
   ├──▶ 4. Object Tracking (Centroid Tracker)
   ├──▶ 5. Risk Assessment (Pixel Distance & Risk Rules)
   ├──▶ 6. Alert Management (Cooldown & gTTS Voice Output)
   └──▶ 7. Streamlit Dashboard (Live HUD, Logs, Charts & CSV Export)
```

### Core Modules

- **`detection/object_detection.py`**: Loads `ssd_mobilenet_v2/2` from TensorFlow Hub (`load_detector`) and runs inference (`detect_objects`) with a configurable confidence threshold.
- **`detection/face_detection.py`**: `FaceMouthDetector` identifies 468+ facial landmarks (`RunningMode.IMAGE`) and extracts `face_box` and `mouth_box`.
- **`detection/hand_detection.py`**: `HandDetector` detects up to 2 hands, 21 landmarks per hand, bounding boxes, and 5 fingertip coordinates (`thumb`, `index`, `middle`, `ring`, `pinky`).
- **`tracking/object_tracking.py`**: `CentroidTracker` associates bounding-box centroids across consecutive frames using Euclidean distance (`max_distance=80`, `max_disappeared=10`).
- **`safety/risk_assessment.py`**: `RiskAssessment` classifies detections into `HIGH`, `MEDIUM`, or `UNKNOWN` priority and checks proximity against `warning_distance` (default `150` px).
- **`alerts/alert_manager.py`**: `AlertManager` enforces alert cooldown (`cooldown=3` s) and synthesizes MP3 speech alerts via `generate_voice_alert()` using `gTTS`.
- **`main.py`**: Unified pipeline orchestration (`load_vision_models`, `initialize_system`, `process_frame_detailed`, `process_frame`, `run_image`, `run_video`).
- **`dashboard/`**: Streamlit frontend (`app.py`, `components.py`, `styles.py`).

---

## 6. Pretrained Object Detection Model & COCO Class Mapping

BabyGuard AI loads **SSD MobileNet V2** from TensorFlow Hub (`https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2`) without custom model training.

### Selected COCO Labels (`detection/object_detection.py`)

| Class ID | Object | Class ID | Object |
|---:|---|---:|---|
| 1 | `person` | 57 | `carrot` |
| 44 | `bottle` | 58 | `hot dog` |
| 47 | `cup` | 59 | `pizza` |
| 50 | `spoon` | 60 | `donut` |
| 51 | `bowl` | 61 | `cake` |
| 52 | `banana` | 77 | `cell phone` |
| 53 | `apple` | 84 | `book` |
| 54 | `sandwich` | 88 | `teddy bear` |
| 55 | `orange` | 90 | `toothbrush` |
| 56 | `broccoli` | | |

> **Note:** These are selected classes from the pretrained COCO label set. Labels such as `battery`, `plastic_object`, `small_object`, and `toy` are configured in the risk engine as placeholders and require a custom-trained detector to be recognized specifically.

---

## 7. Face, Mouth, and Hand Detection (MediaPipe)

### Face & Mouth Landmarker (`detection/face_detection.py`)
- Uses `models/face_landmarker.task` in `IMAGE` mode (`num_faces=1`, confidence thresholds `0.5`).
- Computes `mouth_box` from 24 MediaPipe mouth landmark indices:
  ```python
  MOUTH_INDICES = [
      61, 146, 91, 181, 84, 17,
      314, 405, 321, 375, 291,
      78, 95, 88, 178, 87, 14,
      317, 402, 318, 324, 308,
      13, 14
  ]
  ```
- **Limitation:** Facial landmark geometry does not detect eating, swallowing, or choking.

### Hand Landmarker (`detection/hand_detection.py`)
- Uses `models/hand_landmarker.task` in `IMAGE` mode (`num_hands=2`, confidence thresholds `0.5`).
- Tracks all 21 hand landmarks and highlights the 5 fingertips: Thumb (`4`), Index (`8`), Middle (`12`), Ring (`16`), and Pinky (`20`).

---

## 8. Rule-Based Risk Assessment & Distance Formula

In `safety/risk_assessment.py`:

- **Default High-Priority Labels:** `battery`, `cell phone`, `plastic_object`, `small_object`, `toy` *(customizable interactively in the Streamlit UI)*
- **Default Medium-Priority Labels:** `banana`, `apple`, `orange`, `carrot`, `spoon`, `bowl`, `bottle`, `cup`, `sandwich`
- **Unknown:** Any detected class outside these sets, or when `mouth_box` is not detected.

### Object-to-Mouth Pixel Distance

Distance is computed between the mouth center $(x_1, y_1)$ and the object bounding-box center $(x_2, y_2)$:

$$d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$$

When $d \le \text{warning\_distance}$ (default `150` pixels), `near_mouth` is `True` and an alert is raised. This is an image-space pixel approximation, not a real-world physical depth measurement.

---

## 9. Alert Management Using gTTS

`AlertManager` (`alerts/alert_manager.py`) filters `near_mouth` risks, enforces a configurable cooldown (`cooldown=3` seconds by default) to prevent frame-by-frame spam, and generates MP3 voice alerts via `gTTS` (`generate_voice_alert()`). In the Streamlit frontend, spoken alerts are cached per message and played in-browser through `st.audio(..., autoplay=True)` when enabled.

> **Note:** `gTTS` requires an active internet connection to synthesize audio.

---

## 10. Streamlit Dashboard Features

The frontend (`dashboard/app.py`, `dashboard/components.py`, `dashboard/styles.py`) provides:

- **Multi-Page Navigation:** `Home`, `Live Dashboard`, `Detections & Charts`, and `Alert Logs`.
- **5 Input & Camera Modes:**
  1. **Live Browser Webcam (WebRTC)** (`streamlit-webrtc` with automatic STUN/localhost ICE fallback and auto-refreshing HUD telemetry).
  2. **Local Device Camera (OpenCV)** (`cv2.VideoCapture` live loop for local desktop runs).
  3. **Camera Snapshot** (`st.camera_input` single-frame browser capture that works on any browser/network).
  4. **Image Upload** (`jpg`, `jpeg`, `png`, `webp`) with side-by-side Original vs. Annotated view and PNG download.
  5. **Video Analysis** (`mp4`, `mov`, `avi`, `mkv`) with configurable frame stride, max frames, live preview, and downloadable annotated MP4.
- **Interactive Controls:** Adjustable `Model Confidence`, `Proximity Warning Distance (px)`, `Alert Cooldown (sec)`, `gTTS Voice Alert` toggle, visual overlay checkboxes, and customisable `High-Priority Risk Objects`.
- **Live Telemetry & Analytics:** Dark HUD status card, monospace **System Logs & Warning History**, **Alert Frequency Over Time** bar chart, **Object Proximity History (px)** line chart with threshold rule, and CSV alert log export.

---

## 11. Project Folder Structure

```text
BabyGuard-AI/
├── .streamlit/
│   └── config.toml                 # Streamlit theme and server settings
├── alerts/
│   └── alert_manager.py            # Cooldown alert manager & gTTS MP3 generator
├── dashboard/
│   ├── app.py                      # Main Streamlit application
│   ├── components.py               # Modular UI sections, HUD, logs & Altair charts
│   └── styles.py                   # Custom CSS design system
├── detection/
│   ├── __init__.py
│   ├── face_detection.py           # MediaPipe Face & Mouth Landmarker
│   ├── hand_detection.py           # MediaPipe 21-point Hand Landmarker
│   └── object_detection.py         # TF Hub SSD MobileNet V2 loader & detector
├── models/
│   ├── face_landmarker.task        # Pretrained MediaPipe Face Landmarker asset
│   └── hand_landmarker.task        # Pretrained MediaPipe Hand Landmarker asset
├── safety/
│   └── risk_assessment.py          # Rule-based risk & pixel proximity logic
├── tracking/
│   └── object_tracking.py          # Euclidean Centroid Tracker
├── .gitignore
├── main.py                         # Pipeline initialization, frame processing & CLI
├── packages.txt                    # Linux OpenGL/GLES & GLib libs for cloud deploy
├── README.md
└── requirements.txt                # Python dependencies
```

---

## 12. Installation & Running Locally

### Prerequisites
- Python **3.10 – 3.12** recommended (TensorFlow/MediaPipe prebuilt wheels)

### Setup
```bash
git clone https://github.com/mskmorningstar/BabyGuard-AI.git
cd BabyGuard-AI

python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```
Open `http://localhost:8501` in your browser (`localhost` or `https://` is required by browsers for webcam `getUserMedia` permissions).

### Run via CLI (`main.py`)
```bash
python main.py --image path/to/image.jpg
python main.py --video path/to/video.mp4
```

---

## 13. Deploying on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app.
3. Select repository `mskmorningstar/BabyGuard-AI`, branch `main`, and set **Main file path** to:
   ```text
   dashboard/app.py
   ```
4. `requirements.txt` and `packages.txt` (`libegl1`, `libgl1`, `libgles2`, `libglx0`, `libopengl0`, `libglib2.0-0`) are configured automatically for headless Linux containers.

---

## 14. Testing & Verification Scope

| Module / Feature | Expected Behavior |
|---|---|
| Object Detection | Supported COCO objects and bounding boxes |
| Face & Mouth Detection | Face bounding box and mouth region box |
| Hand Detection | Hand bounding boxes, 21 landmarks, and fingertip labels |
| Object Tracking | Persistent centroid IDs across consecutive frames |
| Risk Assessment | Risk category (`HIGH`/`MEDIUM`/`UNKNOWN`) and pixel distance |
| Alert Manager & gTTS | Cooldown-managed alerts and generated MP3 speech |
| Streamlit Dashboard | Multi-page UI, camera/upload modes, logs, charts, and CSV export |

---

## 15. Limitations & Safety Statement

1. **Pretrained COCO Scope:** SSD MobileNet V2 is limited to pretrained COCO classes; batteries, plastic fragments, and many small hazards are not dedicated classes.
2. **No Medical / Behavioral Inference:** MediaPipe landmarks do not detect eating, swallowing, or choking, nor can the system judge age-specific food safety.
3. **2D Image-Space Proximity:** Pixel distance is sensitive to camera distance, angle, lighting, occlusion, and motion blur, and does not equal true 3D physical distance.
4. **Tracking & Rule Simplicity:** Centroid tracking IDs may swap when objects overlap; risk rules are heuristic, not medically validated.

> **Safety Statement:** BabyGuard AI is an experimental computer-vision assistance prototype. It must **never** replace direct adult supervision or be relied upon to determine whether a baby is safe from choking.

---

## 16. Future Scope

- Training or fine-tuning a custom hazard detector for batteries, coins, and small plastic objects.
- Hand-object interaction and grasp analysis.
- Depth-aware proximity estimation and temporal action recognition.
- Hardware alert integration (e.g., ESP32/Arduino buzzer or caregiver push notifications).
- Persistent database logging and multi-camera room views.
