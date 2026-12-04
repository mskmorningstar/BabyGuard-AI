import os
import sys
import time
import socket
import tempfile
import threading
import hashlib
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path regardless of working directory or deploy entry point
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(DASHBOARD_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from main import load_vision_models, process_frame_detailed
from detection.object_detection import COCO_LABELS
from tracking.object_tracking import CentroidTracker
from safety.risk_assessment import RiskAssessment
from alerts.alert_manager import AlertManager, GTTS_AVAILABLE
from dashboard.styles import DASHBOARD_CSS
from dashboard.components import (
    determine_overall_status,
    closest_mouth_distance,
    encode_png_bytes,
    render_top_navbar,
    render_home_page,
    render_hud_card,
    render_kpi_row,
    play_voice_alert,
    render_system_logs,
    render_analytics_charts,
    render_disclaimer,
    render_coco_specs_table,
)

try:
    import av
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
    WEBRTC_AVAILABLE = True
except ImportError:
    av = None
    VideoProcessorBase = object
    WebRtcMode = None
    WEBRTC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODE_WEBRTC = "📹 Live Browser Webcam (WebRTC)"
MODE_LOCAL_CAM = "🖥️ Local Device Camera (OpenCV)"
MODE_SNAPSHOT = "📸 Camera Snapshot"
MODE_IMAGE = "🖼️ Image Upload"
MODE_VIDEO = "🎞️ Video Analysis"
ALL_MODES = [MODE_WEBRTC, MODE_LOCAL_CAM, MODE_SNAPSHOT, MODE_IMAGE, MODE_VIDEO]


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BabyGuard AI — Real-Time Safety Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Vision Models & Session State
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_vision_models():
    """Load TensorFlow SSD MobileNet V2 and MediaPipe models once and warm up inference."""
    detector, face_model, hand_model = load_vision_models()
    model_lock = threading.Lock()

    # Warm up TF & MediaPipe graphs once so the first live camera frame does not stall WebRTC
    dummy = np.zeros((160, 160, 3), dtype=np.uint8)
    warm_models = (
        detector,
        face_model,
        hand_model,
        CentroidTracker(),
        RiskAssessment(),
        AlertManager(),
    )
    with model_lock:
        process_frame_detailed(dummy, warm_models, bypass_cooldown=True)

    return detector, face_model, hand_model, model_lock


def get_rtc_configuration():
    """Return STUN config if reachable, else direct localhost ICE config to avoid timeouts."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.8)
        sock.connect(("stun.l.google.com", 19302))
        sock.close()
        return {
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["stun:stun1.l.google.com:19302"]},
            ]
        }
    except OSError:
        return {"iceServers": []}


def init_session_state():
    """Initialize per-session state cleanly."""
    default_risk = RiskAssessment()
    all_categories = sorted(
        set(COCO_LABELS.values())
        | default_risk.high_risk_objects
        | default_risk.medium_risk_objects
    )

    defaults = {
        "active_page": "Home",
        "selected_source": MODE_WEBRTC,
        "pending_source": None,
        "alert_history": [],
        "system_logs": [],
        "proximity_history": [],
        "logged_keys": set(),
        "total_frames_analyzed": 0,
        "risk_reference": default_risk,
        "all_categories": all_categories,
        "custom_high_risk": sorted(default_risk.high_risk_objects),
        "voice_alert_manager": AlertManager(cooldown=3),
        "tts_audio_cache": {},
        "local_cam_running": False,
        "last_webrtc_alert_ts": None,
        "last_webrtc_prox_ts": None,
        "latest_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


def build_pipeline_models(
    vision_models,
    warning_distance,
    cooldown,
    high_risk_set=None,
    tracker=None,
    alert_manager=None,
):
    """Assemble the 6-tuple expected by main.process_frame_detailed."""
    detector, face_model, hand_model, _ = vision_models
    risk_model = RiskAssessment(warning_distance=warning_distance)
    if high_risk_set is not None:
        risk_model.high_risk_objects = set(high_risk_set)

    return (
        detector,
        face_model,
        hand_model,
        tracker if tracker is not None else CentroidTracker(),
        risk_model,
        alert_manager if alert_manager is not None else AlertManager(cooldown=cooldown),
    )


def record_frame_telemetry(result, source_label, dedup_key=None, voice_triggered=False):
    """Record system logs, alert history, and proximity history for charts."""
    st.session_state.latest_result = result
    now_hms = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    now_full = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    is_dup = dedup_key is not None and dedup_key in st.session_state.logged_keys
    if is_dup:
        return

    risks = result.get("risks", [])
    alerts = result.get("alerts", [])

    # Record proximity readings for Object Proximity History chart
    for r in risks:
        dist = r.get("distance_pixels")
        if isinstance(dist, (int, float)):
            st.session_state.proximity_history.append(
                {
                    "Step": len(st.session_state.proximity_history) + 1,
                    "Time": now_hms,
                    "Object": r.get("object", "unknown"),
                    "Distance (px)": float(dist),
                    "Risk": r.get("risk", "UNKNOWN"),
                }
            )
    st.session_state.proximity_history = st.session_state.proximity_history[-120:]

    # Record alerts & monospace system log lines
    if alerts:
        for alert in alerts:
            lvl = alert.get("level", "UNKNOWN")
            obj = alert.get("object", "-")
            dist = alert.get("distance_pixels", "-")
            msg = alert.get("message", "")

            st.session_state.alert_history.insert(
                0,
                {
                    "Timestamp": now_full,
                    "Source": source_label,
                    "Level": lvl,
                    "Object": obj,
                    "Distance (px)": dist,
                    "Message": msg,
                },
            )
            voice_note = " — Voice Alert Triggered!" if voice_triggered else ""
            st.session_state.system_logs.insert(
                0,
                {
                    "ts": now_hms,
                    "level": lvl,
                    "message": f"{msg} (object={obj}, distance={dist}px){voice_note}",
                },
            )
    else:
        num_obj = len(result.get("detections", []))
        num_hands = len(result.get("hands", []))
        face_status = "face localized" if result.get("face_data") else "no face detected"
        st.session_state.system_logs.insert(
            0,
            {
                "ts": now_hms,
                "level": "INFO",
                "message": f"[{source_label}] {num_obj} object(s), {num_hands} hand(s), {face_status}.",
            },
        )

    st.session_state.alert_history = st.session_state.alert_history[:200]
    st.session_state.system_logs = st.session_state.system_logs[:150]

    if dedup_key is not None:
        st.session_state.logged_keys.add(dedup_key)


def make_alert_headline(result):
    """Build concise HUD banner headline for a frame result."""
    alerts = result.get("alerts", [])
    if alerts:
        top = alerts[0]
        lvl = top.get("level", "HIGH")
        prefix = "CRITICAL" if lvl == "HIGH" else "WARNING"
        return f"{prefix}: {top.get('message', 'Object detected near mouth!')}"
    if result.get("face_data") is None:
        return "STANDBY: Face / mouth not detected in frame"
    return "SAFE ZONE: No hazardous object within mouth radius"


# ---------------------------------------------------------------------------
# WebRTC Live Video Processor
# ---------------------------------------------------------------------------
if WEBRTC_AVAILABLE:
    class BabyGuardVideoProcessor(VideoProcessorBase):
        """Thread-safe real-time WebRTC frame processor."""

        def __init__(self, vision_models):
            self.vision_models = vision_models
            self.tracker = CentroidTracker()
            self.risk_model = RiskAssessment()
            self.alert_manager = AlertManager()
            self._param_lock = threading.Lock()
            self._state_lock = threading.Lock()

            self.threshold = 0.40
            self.warning_distance = 150
            self.cooldown = 3
            self.high_risk_set = set(self.risk_model.high_risk_objects)
            self.draw_objects = True
            self.draw_face = True
            self.draw_hands = True
            self.draw_tracking = True
            self.draw_alert_banner = True

            self._prev_time = time.time()
            self._latest_telemetry = None

        def update_settings(
            self,
            threshold,
            warning_distance,
            cooldown,
            high_risk_set,
            draw_objects,
            draw_face,
            draw_hands,
            draw_tracking,
            draw_alert_banner,
        ):
            with self._param_lock:
                self.threshold = threshold
                self.warning_distance = warning_distance
                self.cooldown = cooldown
                self.high_risk_set = set(high_risk_set)
                self.draw_objects = draw_objects
                self.draw_face = draw_face
                self.draw_hands = draw_hands
                self.draw_tracking = draw_tracking
                self.draw_alert_banner = draw_alert_banner

        def get_latest_telemetry(self):
            with self._state_lock:
                return dict(self._latest_telemetry) if self._latest_telemetry else None

        def recv(self, frame):
            image = frame.to_ndarray(format="bgr24")

            with self._param_lock:
                threshold = self.threshold
                warning_distance = self.warning_distance
                cooldown = self.cooldown
                self.risk_model.high_risk_objects = set(self.high_risk_set)
                draw_objects = self.draw_objects
                draw_face = self.draw_face
                draw_hands = self.draw_hands
                draw_tracking = self.draw_tracking
                draw_alert_banner = self.draw_alert_banner

            detector, face_model, hand_model, model_lock = self.vision_models
            models = (
                detector,
                face_model,
                hand_model,
                self.tracker,
                self.risk_model,
                self.alert_manager,
            )

            try:
                with model_lock:
                    result = process_frame_detailed(
                        image,
                        models,
                        threshold=threshold,
                        warning_distance=warning_distance,
                        cooldown=cooldown,
                        draw_objects=draw_objects,
                        draw_face=draw_face,
                        draw_hands=draw_hands,
                        draw_tracking=draw_tracking,
                        draw_alert_banner=draw_alert_banner,
                        bypass_cooldown=False,
                    )

                now = time.time()
                fps = 1.0 / max(now - self._prev_time, 1e-5)
                self._prev_time = now

                out_frame = result["frame"]
                status_label, _, _ = determine_overall_status(result)
                cv2.rectangle(
                    out_frame,
                    (0, out_frame.shape[0] - 32),
                    (out_frame.shape[1], out_frame.shape[0]),
                    (13, 43, 56),
                    -1,
                )
                cv2.putText(
                    out_frame,
                    f"BabyGuard AI | FPS: {fps:.1f} | Objects: {len(result['detections'])} | Hands: {len(result['hands'])} | {status_label}",
                    (10, out_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (248, 250, 252),
                    1,
                )

                with self._state_lock:
                    self._latest_telemetry = {
                        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                        "fps": round(fps, 1),
                        "status": status_label,
                        "headline": make_alert_headline(result),
                        "num_objects": len(result["detections"]),
                        "num_tracks": len(result["tracked_objects"]),
                        "num_hands": len(result["hands"]),
                        "closest_px": closest_mouth_distance(result["risks"]),
                        "detections": result["detections"],
                        "risks": result["risks"],
                        "alerts": result["alerts"],
                    }

                return av.VideoFrame.from_ndarray(out_frame, format="bgr24")

            except Exception as exc:
                print(f"WebRTC frame processing error: {exc}")
                return av.VideoFrame.from_ndarray(image, format="bgr24")


# ---------------------------------------------------------------------------
# Apply pending programmatic source changes BEFORE instantiating sidebar radio
# ---------------------------------------------------------------------------
if st.session_state.get("pending_source") is not None:
    st.session_state.selected_source = st.session_state.pending_source
    st.session_state.pending_source = None

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ BabyGuard Control")
    st.caption("Configure detection, proximity rules & overlays")
    st.divider()

    mode = st.radio(
        "Upload Image or Camera Stream",
        options=ALL_MODES,
        key="selected_source",
    )
    if mode != MODE_LOCAL_CAM and st.session_state.local_cam_running:
        st.session_state.local_cam_running = False

    st.divider()
    confidence_threshold = st.slider(
        "Model Confidence",
        min_value=0.15,
        max_value=0.90,
        value=0.40,
        step=0.05,
        help="Minimum SSD MobileNet V2 detection confidence.",
    )

    warning_distance = st.slider(
        "Proximity Warning Distance (px)",
        min_value=50,
        max_value=350,
        value=150,
        step=10,
        help="Pixel threshold around mouth center.",
    )

    alert_cooldown = st.slider(
        "Alert Cooldown (sec)",
        min_value=0,
        max_value=15,
        value=3,
        step=1,
    )

    st.divider()
    enable_voice_alerts = st.checkbox(
        "gTTS Voice Alert",
        value=True,
        disabled=not GTTS_AVAILABLE,
    )
    draw_hands = st.checkbox("Hand Landmarks", value=True)
    draw_face = st.checkbox("Face & Mouth Mesh", value=True)
    draw_objects = st.checkbox("Object Bounding Boxes", value=True)
    draw_tracking = st.checkbox("Object Tracking IDs & Proximity Lines", value=True)
    draw_alert_banner = st.checkbox("In-Frame Critical Banner", value=True)

    st.divider()
    custom_high = st.multiselect(
        "High-Priority Risk Objects",
        options=st.session_state.all_categories,
        default=st.session_state.custom_high_risk,
        help="Promote COCO objects (e.g. cup, bottle, spoon, teddy bear) to HIGH risk.",
    )
    st.session_state.custom_high_risk = custom_high

    st.caption(f"Frames analyzed: **{st.session_state.total_frames_analyzed}**")


# ---------------------------------------------------------------------------
# Top Navbar
# ---------------------------------------------------------------------------
is_live_now = st.session_state.active_page == "Live Dashboard" and (
    mode == MODE_LOCAL_CAM and st.session_state.local_cam_running
)
render_top_navbar(st.session_state.active_page, is_live=is_live_now)


# ---------------------------------------------------------------------------
# Load Cached Vision Models (only needed on active monitoring or lazily ready)
# ---------------------------------------------------------------------------
def ensure_vision_models():
    try:
        with st.spinner("Loading TensorFlow SSD MobileNet V2 & MediaPipe models..."):
            return get_cached_vision_models()
    except Exception as err:
        st.error(
            f"Failed to load AI vision models: `{err}`\n\n"
            "Verify `models/face_landmarker.task`, `models/hand_landmarker.task`, "
            "and `requirements.txt` dependencies."
        )
        st.stop()


# ===========================================================================
# PAGE 1: HOME
# ===========================================================================
if st.session_state.active_page == "Home":
    render_home_page(st.session_state.all_categories)
    render_disclaimer()


# ===========================================================================
# PAGE 2: LIVE DASHBOARD (Reference Image 1 Layout)
# ===========================================================================
elif st.session_state.active_page == "Live Dashboard":
    vision_models = ensure_vision_models()
    st.markdown("### BabyGuard AI Dashboard")

    # -----------------------------------------------------------------------
    # Source 1: Live Browser Webcam (WebRTC)
    # -----------------------------------------------------------------------
    if mode == MODE_WEBRTC:
        st.markdown(
            """
            <div style="background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px; padding:0.6rem 0.9rem; color:#1e3a8a; font-size:0.84rem; margin-bottom:0.8rem;">
                <strong>Camera Access:</strong> Browsers allow webcam capture on <code>http://localhost:8501</code>
                or <code>https://</code>. Click <strong>START</strong> below, or switch to
                <strong>Local Device Camera (OpenCV)</strong> / <strong>Camera Snapshot</strong> in the sidebar.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not WEBRTC_AVAILABLE:
            st.error("`streamlit-webrtc` / `av` not installed. Choose **Local Device Camera (OpenCV)** or **Camera Snapshot**.")
        else:
            vp_col, hud_col = st.columns([1.65, 1.0], gap="large")

            with vp_col:
                ctx = webrtc_streamer(
                    key="babyguard-live-camera",
                    mode=WebRtcMode.SENDRECV,
                    video_processor_factory=lambda: BabyGuardVideoProcessor(vision_models),
                    media_stream_constraints={
                        "video": True,
                        "audio": False,
                    },
                    rtc_configuration=get_rtc_configuration(),
                    video_receiver_size=1,
                    async_processing=True,
                )

            if ctx.video_processor is not None:
                ctx.video_processor.update_settings(
                    threshold=confidence_threshold,
                    warning_distance=warning_distance,
                    cooldown=alert_cooldown,
                    high_risk_set=st.session_state.custom_high_risk,
                    draw_objects=draw_objects,
                    draw_face=draw_face,
                    draw_hands=draw_hands,
                    draw_tracking=draw_tracking,
                    draw_alert_banner=draw_alert_banner,
                )

            def _render_webrtc_hud():
                if ctx.video_processor is None:
                    render_hud_card(
                        status_label="STANDBY",
                        banner_class="hud-banner-caution",
                        alert_headline="STANDBY: Click START on the camera panel",
                        confidence_threshold=confidence_threshold,
                        warning_distance=warning_distance,
                        num_objects=0,
                        num_hands=0,
                        num_tracks=0,
                        closest_px=None,
                    )
                    return

                telemetry = ctx.video_processor.get_latest_telemetry()
                if not telemetry:
                    render_hud_card(
                        status_label="INITIALIZING",
                        banner_class="hud-banner-caution",
                        alert_headline="Waiting for initial WebRTC camera frames...",
                        confidence_threshold=confidence_threshold,
                        warning_distance=warning_distance,
                        num_objects=0,
                        num_hands=0,
                        num_tracks=0,
                        closest_px=None,
                    )
                    return

                banner_map = {
                    "CRITICAL": "hud-banner-critical",
                    "CAUTION": "hud-banner-caution",
                    "SAFE": "hud-banner-safe",
                }
                render_hud_card(
                    status_label=telemetry["status"],
                    banner_class=banner_map.get(telemetry["status"], "hud-banner-caution"),
                    alert_headline=telemetry["headline"],
                    confidence_threshold=confidence_threshold,
                    warning_distance=warning_distance,
                    num_objects=telemetry["num_objects"],
                    num_hands=telemetry["num_hands"],
                    num_tracks=telemetry["num_tracks"],
                    closest_px=telemetry["closest_px"],
                    fps=telemetry["fps"],
                )

                alerts = telemetry.get("alerts", [])
                ts_key = telemetry["timestamp"]
                if st.session_state.last_webrtc_prox_ts != ts_key:
                    st.session_state.last_webrtc_prox_ts = ts_key
                    if alerts or telemetry.get("risks"):
                        record_frame_telemetry(
                            {
                                "detections": telemetry.get("detections", []),
                                "hands": [{}] * telemetry["num_hands"],
                                "face_data": {} if telemetry["status"] != "NO FACE" else None,
                                "risks": telemetry.get("risks", []),
                                "alerts": alerts,
                            },
                            source_label="WebRTC Live",
                            voice_triggered=bool(alerts and enable_voice_alerts),
                        )

                if alerts:
                    play_voice_alert(
                        st.session_state.voice_alert_manager,
                        alerts,
                        enable_voice=enable_voice_alerts,
                        autoplay=True,
                    )

            with hud_col:
                fragment_decorator = getattr(st, "fragment", None)
                if fragment_decorator is not None and ctx.state.playing:
                    @fragment_decorator(run_every=1.5)
                    def _live_hud_fragment():
                        _render_webrtc_hud()

                    _live_hud_fragment()
                else:
                    _render_webrtc_hud()
                    if ctx.video_processor is not None:
                        if st.button("Refresh Live HUD", width="stretch"):
                            st.rerun()

    # -----------------------------------------------------------------------
    # Source 2: Local Device Camera (OpenCV)
    # -----------------------------------------------------------------------
    elif mode == MODE_LOCAL_CAM:
        c_idx, c_start, c_stop = st.columns([1, 1, 1])
        with c_idx:
            camera_index = st.selectbox("Camera Device Index", options=[0, 1, 2], index=0)
        with c_start:
            if st.button("▶ Start Local Camera", type="primary", width="stretch"):
                st.session_state.local_cam_running = True
                st.rerun()
        with c_stop:
            if st.button("⏹ Stop Camera", width="stretch"):
                st.session_state.local_cam_running = False
                st.rerun()

        if st.session_state.local_cam_running:
            cap = cv2.VideoCapture(int(camera_index))
            if not cap.isOpened():
                st.session_state.local_cam_running = False
                st.error(
                    f"Unable to open local hardware camera index `{camera_index}` "
                    "(macOS TCC or sandbox denied direct OpenCV camera access). "
                    "Use **Live Browser Webcam (WebRTC)** or **Camera Snapshot**, "
                    "or grant Camera permission in System Settings → Privacy & Security → Camera."
                )
                fb1, fb2 = st.columns(2)
                if fb1.button("Switch to Browser Webcam (WebRTC)", type="primary", width="stretch"):
                    st.session_state.pending_source = MODE_WEBRTC
                    st.rerun()
                if fb2.button("Switch to Camera Snapshot", width="stretch"):
                    st.session_state.pending_source = MODE_SNAPSHOT
                    st.rerun()
            else:
                vp_col, hud_col = st.columns([1.65, 1.0], gap="large")
                frame_slot = vp_col.empty()
                hud_slot = hud_col.empty()
                audio_slot = hud_col.empty()

                tracker = CentroidTracker()
                alert_manager = AlertManager(cooldown=alert_cooldown)
                models = build_pipeline_models(
                    vision_models,
                    warning_distance=warning_distance,
                    cooldown=alert_cooldown,
                    high_risk_set=st.session_state.custom_high_risk,
                    tracker=tracker,
                    alert_manager=alert_manager,
                )
                _, _, _, model_lock = vision_models

                prev_t = time.time()
                try:
                    while st.session_state.local_cam_running:
                        ok, frame = cap.read()
                        if not ok:
                            hud_slot.warning("Failed to read frame from local camera.")
                            break

                        with model_lock:
                            res = process_frame_detailed(
                                frame,
                                models,
                                threshold=confidence_threshold,
                                warning_distance=warning_distance,
                                cooldown=alert_cooldown,
                                draw_objects=draw_objects,
                                draw_face=draw_face,
                                draw_hands=draw_hands,
                                draw_tracking=draw_tracking,
                                draw_alert_banner=draw_alert_banner,
                                bypass_cooldown=False,
                            )

                        now = time.time()
                        fps = 1.0 / max(now - prev_t, 1e-5)
                        prev_t = now
                        st.session_state.total_frames_analyzed += 1

                        status_label, _, banner_cls = determine_overall_status(res)
                        headline = make_alert_headline(res)
                        min_dist = closest_mouth_distance(res["risks"])

                        frame_slot.image(
                            cv2.cvtColor(res["frame"], cv2.COLOR_BGR2RGB),
                            channels="RGB",
                            width="stretch",
                        )

                        with hud_slot.container():
                            render_hud_card(
                                status_label=status_label,
                                banner_class=banner_cls,
                                alert_headline=headline,
                                confidence_threshold=confidence_threshold,
                                warning_distance=warning_distance,
                                num_objects=len(res["detections"]),
                                num_hands=len(res["hands"]),
                                num_tracks=len(res["tracked_objects"]),
                                closest_px=min_dist,
                                fps=fps,
                            )

                        record_frame_telemetry(
                            res,
                            source_label=f"Local Camera #{camera_index}",
                            voice_triggered=bool(res["alerts"] and enable_voice_alerts),
                        )

                        if res["alerts"] and enable_voice_alerts:
                            msg = res["alerts"][0]["message"]
                            audio_bytes = st.session_state.tts_audio_cache.get(msg)
                            if audio_bytes is None:
                                audio_bytes = alert_manager.generate_voice_alert(msg)
                                if audio_bytes:
                                    st.session_state.tts_audio_cache[msg] = audio_bytes
                            if audio_bytes:
                                audio_slot.audio(audio_bytes, format="audio/mp3", autoplay=True)

                        time.sleep(0.02)
                finally:
                    cap.release()
        else:
            st.info("Click **▶ Start Local Camera** above to stream directly from your device webcam.")

    # -----------------------------------------------------------------------
    # Source 3 & 4: Camera Snapshot or Image Upload
    # -----------------------------------------------------------------------
    elif mode in (MODE_SNAPSHOT, MODE_IMAGE):
        if mode == MODE_SNAPSHOT:
            media = st.camera_input("Capture a frame from your browser camera")
            source_name = "Camera Snapshot"
            key_prefix = "snap"
        else:
            media = st.file_uploader(
                "Upload an image (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            source_name = media.name if media else "Image Upload"
            key_prefix = "img"

        if media is not None:
            raw_bytes = media.getvalue()
            img_array = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

            if img_array is None:
                st.error("Unable to decode the provided image.")
            else:
                models = build_pipeline_models(
                    vision_models,
                    warning_distance=warning_distance,
                    cooldown=alert_cooldown,
                    high_risk_set=st.session_state.custom_high_risk,
                )
                _, _, _, model_lock = vision_models
                with model_lock:
                    res = process_frame_detailed(
                        img_array,
                        models,
                        threshold=confidence_threshold,
                        warning_distance=warning_distance,
                        cooldown=alert_cooldown,
                        draw_objects=draw_objects,
                        draw_face=draw_face,
                        draw_hands=draw_hands,
                        draw_tracking=draw_tracking,
                        draw_alert_banner=draw_alert_banner,
                        bypass_cooldown=True,
                    )

                st.session_state.total_frames_analyzed += 1
                img_hash = hashlib.md5(raw_bytes).hexdigest()[:12]
                dedup_key = f"{key_prefix}:{img_hash}:{confidence_threshold}:{warning_distance}:{','.join(sorted(st.session_state.custom_high_risk))}"
                record_frame_telemetry(
                    res,
                    source_label=source_name,
                    dedup_key=dedup_key,
                    voice_triggered=bool(res["alerts"] and enable_voice_alerts),
                )

                vp_col, hud_col = st.columns([1.65, 1.0], gap="large")
                with vp_col:
                    view_opt = st.radio(
                        "Display Mode",
                        ["Annotated Feed", "Side-by-Side Comparison"],
                        horizontal=True,
                        label_visibility="collapsed",
                    )
                    if view_opt == "Side-by-Side Comparison":
                        c_o, c_a = st.columns(2)
                        c_o.image(cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB), caption="Original", width="stretch")
                        c_a.image(cv2.cvtColor(res["frame"], cv2.COLOR_BGR2RGB), caption="BabyGuard AI", width="stretch")
                    else:
                        st.image(cv2.cvtColor(res["frame"], cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")

                    png_bytes = encode_png_bytes(res["frame"])
                    if png_bytes:
                        st.download_button(
                            "Download Annotated Frame (PNG)",
                            data=png_bytes,
                            file_name="babyguard_output.png",
                            mime="image/png",
                            width="stretch",
                        )

                with hud_col:
                    status_label, _, banner_cls = determine_overall_status(res)
                    render_hud_card(
                        status_label=status_label,
                        banner_class=banner_cls,
                        alert_headline=make_alert_headline(res),
                        confidence_threshold=confidence_threshold,
                        warning_distance=warning_distance,
                        num_objects=len(res["detections"]),
                        num_hands=len(res["hands"]),
                        num_tracks=len(res["tracked_objects"]),
                        closest_px=closest_mouth_distance(res["risks"]),
                    )
                    play_voice_alert(
                        st.session_state.voice_alert_manager,
                        res["alerts"],
                        enable_voice=enable_voice_alerts,
                        autoplay=True,
                    )
        else:
            st.info("Provide a camera snapshot or image above to inspect objects, landmarks, and proximity alerts.")

    # -----------------------------------------------------------------------
    # Source 5: Video Analysis
    # -----------------------------------------------------------------------
    elif mode == MODE_VIDEO:
        video_file = st.file_uploader(
            "Upload a video clip (MP4, MOV, AVI, MKV)",
            type=["mp4", "mov", "avi", "mkv"],
        )
        c1, c2 = st.columns(2)
        with c1:
            frame_stride = st.slider("Analyze every Nth frame", 1, 15, 3)
        with c2:
            max_frames = st.number_input("Max analyzed frames (0 = all)", 0, 5000, 150, step=30)

        if video_file is not None and st.button("Run Video Analysis", type="primary"):
            suffix = os.path.splitext(video_file.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                tmp_in.write(video_file.getvalue())
                in_path = tmp_in.name
            out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

            cap = cv2.VideoCapture(in_path)
            if not cap.isOpened():
                st.error("Unable to open the uploaded video file.")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

                writer = cv2.VideoWriter(
                    out_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    max(fps / frame_stride, 1.0),
                    (width, height),
                )
                tracker = CentroidTracker()
                alert_manager = AlertManager(cooldown=alert_cooldown)
                models = build_pipeline_models(
                    vision_models,
                    warning_distance=warning_distance,
                    cooldown=alert_cooldown,
                    high_risk_set=st.session_state.custom_high_risk,
                    tracker=tracker,
                    alert_manager=alert_manager,
                )
                _, _, _, model_lock = vision_models

                progress_bar = st.progress(0, text="Analyzing video...")
                vp_col, hud_col = st.columns([1.65, 1.0], gap="large")
                preview_slot = vp_col.empty()
                hud_slot = hud_col.empty()

                frame_idx = 0
                analyzed = 0
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if frame_idx % frame_stride == 0:
                            with model_lock:
                                res = process_frame_detailed(
                                    frame,
                                    models,
                                    threshold=confidence_threshold,
                                    warning_distance=warning_distance,
                                    cooldown=alert_cooldown,
                                    draw_objects=draw_objects,
                                    draw_face=draw_face,
                                    draw_hands=draw_hands,
                                    draw_tracking=draw_tracking,
                                    draw_alert_banner=draw_alert_banner,
                                    bypass_cooldown=False,
                                )
                            writer.write(res["frame"])
                            analyzed += 1
                            st.session_state.total_frames_analyzed += 1
                            sec = frame_idx / fps
                            record_frame_telemetry(
                                res,
                                source_label=f"{video_file.name} @ {sec:.1f}s",
                                voice_triggered=bool(res["alerts"] and enable_voice_alerts),
                            )

                            if analyzed % 4 == 1:
                                preview_slot.image(
                                    cv2.cvtColor(res["frame"], cv2.COLOR_BGR2RGB),
                                    caption=f"Frame {frame_idx} ({sec:.1f}s)",
                                    width="stretch",
                                )
                                status_label, _, banner_cls = determine_overall_status(res)
                                with hud_slot.container():
                                    render_hud_card(
                                        status_label=status_label,
                                        banner_class=banner_cls,
                                        alert_headline=make_alert_headline(res),
                                        confidence_threshold=confidence_threshold,
                                        warning_distance=warning_distance,
                                        num_objects=len(res["detections"]),
                                        num_hands=len(res["hands"]),
                                        num_tracks=len(res["tracked_objects"]),
                                        closest_px=closest_mouth_distance(res["risks"]),
                                        fps=fps,
                                    )

                            if max_frames > 0 and analyzed >= max_frames:
                                break
                        frame_idx += 1
                        if total_frames > 0:
                            progress_bar.progress(min(frame_idx / total_frames, 1.0))
                finally:
                    cap.release()
                    writer.release()

                progress_bar.progress(1.0, text=f"Completed ({analyzed} frames analyzed)")
                if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                    with open(out_path, "rb") as f:
                        st.download_button(
                            "Download Annotated Video (MP4)",
                            data=f.read(),
                            file_name=f"babyguard_{video_file.name.rsplit('.', 1)[0]}.mp4",
                            mime="video/mp4",
                        )

            for p in (in_path, out_path):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    # -----------------------------------------------------------------------
    # Bottom Dashboard Sections: System Logs & Dual Charts (Reference Image 1)
    # -----------------------------------------------------------------------
    st.divider()
    render_system_logs(st.session_state.system_logs)
    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    render_analytics_charts(
        st.session_state.alert_history,
        st.session_state.proximity_history,
        warning_distance,
    )
    render_disclaimer()


# ===========================================================================
# PAGE 3: DETECTIONS & CHARTS
# ===========================================================================
elif st.session_state.active_page == "Detections":
    st.markdown("### Detections, Landmarks & Proximity Analytics")

    latest = st.session_state.latest_result
    if latest:
        status_label, tone_cls, _ = determine_overall_status(latest)
        render_kpi_row(
            status_label=status_label,
            tone_class=tone_cls,
            num_objects=len(latest.get("detections", [])),
            num_hands=len(latest.get("hands", [])),
            min_dist=closest_mouth_distance(latest.get("risks", [])),
        )

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("**Latest Risk Assessment**")
            if latest.get("risks"):
                st.dataframe(pd.DataFrame(latest["risks"]), width="stretch", hide_index=True)
            else:
                st.info("No objects assessed in latest frame.")
        with c2:
            st.markdown("**Latest Detected Objects**")
            if latest.get("detections"):
                st.dataframe(pd.DataFrame(latest["detections"]), width="stretch", hide_index=True)
            else:
                st.info("No objects detected in latest frame.")
    else:
        st.info("Run an analysis in **Live Dashboard** first to inspect live detections and landmarks.")

    st.divider()
    render_analytics_charts(
        st.session_state.alert_history,
        st.session_state.proximity_history,
        warning_distance,
    )

    st.divider()
    st.subheader("Pretrained SSD MobileNet V2 COCO Classes")
    render_coco_specs_table()
    render_disclaimer()


# ===========================================================================
# PAGE 4: ALERT LOGS
# ===========================================================================
elif st.session_state.active_page == "Alert Logs":
    st.markdown("### Alert History & System Terminal Logs")

    top_l, top_r = st.columns([3, 1])
    with top_l:
        level_filter = st.multiselect(
            "Filter by Severity",
            options=["HIGH", "MEDIUM", "UNKNOWN"],
            default=["HIGH", "MEDIUM", "UNKNOWN"],
        )
    with top_r:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear All Logs", width="stretch"):
            st.session_state.alert_history = []
            st.session_state.system_logs = []
            st.session_state.proximity_history = []
            st.session_state.logged_keys = set()
            st.rerun()

    if st.session_state.alert_history:
        df_hist = pd.DataFrame(st.session_state.alert_history)
        if level_filter:
            df_hist = df_hist[df_hist["Level"].isin(level_filter)]
        st.dataframe(df_hist, width="stretch", hide_index=True)
        st.download_button(
            "Export Filtered Alert History (CSV)",
            data=df_hist.to_csv(index=False).encode("utf-8"),
            file_name="babyguard_alert_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No alerts recorded in this session yet.")

    st.divider()
    render_system_logs(st.session_state.system_logs)
    render_disclaimer()
