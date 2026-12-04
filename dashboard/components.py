"""Modular UI components matching the BabyGuard AI reference layouts."""

import html
import cv2
import altair as alt
import pandas as pd
import streamlit as st

from detection.object_detection import COCO_LABELS


def determine_overall_status(result):
    """Return (label, tone_class, hud_banner_class) summarizing frame safety."""
    risks = result.get("risks", [])
    face_data = result.get("face_data")

    if any(r.get("near_mouth") and r.get("risk") == "HIGH" for r in risks):
        return "CRITICAL", "kpi-danger", "hud-banner-critical"
    if any(r.get("near_mouth") and r.get("risk") in ("MEDIUM", "UNKNOWN") for r in risks):
        return "CAUTION", "kpi-caution", "hud-banner-caution"
    if face_data is None:
        return "NO FACE", "kpi-neutral", "hud-banner-caution"
    return "SAFE", "kpi-safe", "hud-banner-safe"


def closest_mouth_distance(risks):
    """Return minimum pixel distance to mouth across assessed objects."""
    distances = [
        r["distance_pixels"]
        for r in risks
        if isinstance(r.get("distance_pixels"), (int, float))
    ]
    return min(distances) if distances else None


def encode_png_bytes(bgr_image):
    """Encode a BGR OpenCV image to PNG bytes."""
    ok, buf = cv2.imencode(".png", bgr_image)
    return buf.tobytes() if ok else b""


def navigate_to_monitor(source_mode):
    """Safely schedule a switch to Live Dashboard with a target monitoring source."""
    st.session_state.active_page = "Live Dashboard"
    st.session_state.pending_source = source_mode
    st.rerun()


def render_top_navbar(active_page, is_live=False):
    """Render top brand shell and horizontal page navigation buttons."""
    pill = (
        "<span class='live-pill live-pill-active'><span class='live-dot'></span>LIVE MONITORING</span>"
        if is_live
        else "<span class='live-pill live-pill-standby'>✨ AI MONITOR READY</span>"
    )

    st.markdown(
        f"""
        <div class="bg-navbar">
            <div class="bg-brand">
                <span>🛡️ BabyGuard AI</span>
                <span class="bg-brand-sub">SSD MobileNet V2 + MediaPipe</span>
            </div>
            <div>{pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_cols = st.columns([1, 1.15, 1.25, 1.05, 1.15])
    pages = [
        ("🏠 Home", "Home"),
        ("📹 Live Dashboard", "Live Dashboard"),
        ("📊 Detections & Charts", "Detections"),
        ("📜 Alert Logs", "Alert Logs"),
    ]
    for col, (label, page_key) in zip(nav_cols[:4], pages):
        btn_type = "primary" if active_page == page_key else "secondary"
        if col.button(label, type=btn_type, width="stretch", key=f"nav_{page_key}"):
            st.session_state.active_page = page_key
            st.rerun()

    with nav_cols[4]:
        if st.button("🚀 Launch Camera", type="primary", width="stretch", key="nav_launch"):
            navigate_to_monitor("📹 Live Browser Webcam (WebRTC)")


def render_home_page(available_categories):
    """Render the colourful pink, sky-blue & coral-red hero and capability cards."""
    hero_left, hero_right = st.columns([1.35, 1.0], gap="large")

    with hero_left:
        st.markdown(
            """
            <div class="hero-canvas">
                <div class="hero-kicker">🌸 Smart Infant Safety · Sky &amp; Rose AI Edition</div>
                <h1 class="hero-title">BabyGuard <span class="hero-accent">AI</span></h1>
                <p class="hero-subtitle">
                    Real-Time Baby Safety Monitoring System Using Pretrained Deep Learning Models.
                    Detect surrounding objects, localize mouth &amp; hand landmarks, track object trajectories,
                    and trigger instant gTTS voice alerts.
                </p>
                <div class="hero-chip-row">
                    <span class="chip-sky">💎 Sky-Fast Detection</span>
                    <span class="chip-pink">🌸 Mouth &amp; Hand Mesh</span>
                    <span class="chip-red">🚨 Red-Alert Proximity Guard</span>
                </div>
                <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap: 0.75rem;">
                    <div class="hero-feature-card hf-sky">
                        <div class="hero-feature-icon">🎯</div>
                        <div class="hero-feature-title">Pretrained Object Detection &amp; Tracking</div>
                        <div class="hero-feature-desc">SSD MobileNet V2 (TF Hub) paired with Euclidean Centroid Tracking across frames.</div>
                    </div>
                    <div class="hero-feature-card hf-pink">
                        <div class="hero-feature-icon">👶</div>
                        <div class="hero-feature-title">Facial, Mouth &amp; Hand Landmarks</div>
                        <div class="hero-feature-desc">MediaPipe Face Mesh mouth bounding box and 21-point hand &amp; fingertip detection.</div>
                    </div>
                    <div class="hero-feature-card hf-red">
                        <div class="hero-feature-icon">🔊</div>
                        <div class="hero-feature-title">gTTS Voice &amp; Alert Dashboard</div>
                        <div class="hero-feature-desc">Cooldown-managed proximity warnings with Google Text-to-Speech notifications.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with hero_right:
        st.markdown(
            """
            <div class="glass-panel">
                <h3>✨ Get Started</h3>
                <p style="font-size:0.85rem; color:#fdf2f8; margin-bottom:0.2rem;">
                    Launch a live camera monitor or upload an image/video frame to begin safety analysis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cta1, cta2 = st.columns(2)
        with cta1:
            if st.button("📤 Upload Media", width="stretch", key="home_upload_btn"):
                navigate_to_monitor("🖼️ Image Upload")
        with cta2:
            if st.button("📹 Start Camera Live Stream", type="primary", width="stretch", key="home_cam_btn"):
                navigate_to_monitor("📹 Live Browser Webcam (WebRTC)")

        selected_high = st.multiselect(
            "Select customisable high-risk categories",
            options=available_categories,
            default=st.session_state.custom_high_risk,
            help="Objects in this list trigger CRITICAL/HIGH alerts when near the mouth.",
            key="home_high_risk_select",
        )
        st.session_state.custom_high_risk = selected_high

        z1, z2 = st.columns(2)
        with z1:
            st.markdown(
                "<div class='zone-card zone-safe'><span>🛡️ Safe Zone</span><span>&gt; Radius</span></div>",
                unsafe_allow_html=True,
            )
        with z2:
            st.markdown(
                "<div class='zone-card zone-danger'><span>🚨 Danger Zone</span><span>≤ Radius</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="glass-panel" style="margin-top:0.65rem; padding:0.9rem;">
                <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:0.6rem;">
                    <div class="mini-stat">
                        <div class="mini-stat-label">Supported Objects</div>
                        <div class="mini-stat-val-sky">19 COCO</div>
                    </div>
                    <div class="mini-stat">
                        <div class="mini-stat-label">Alert Cooldown</div>
                        <div class="mini-stat-val-pink">Active</div>
                    </div>
                    <div class="mini-stat">
                        <div class="mini-stat-label">Architecture</div>
                        <div class="mini-stat-val-red">8 Stages</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 🌈 Core Capabilities")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    cards = [
        ("cap-sky", "icon-sky", "📦", "Centroid Object Tracking", "Assigns persistent IDs to detected objects across consecutive frames using Euclidean centroid matching."),
        ("cap-pink", "icon-pink", "👄", "Facial & Landmark Mesh", "Uses 24 MediaPipe mouth landmarks to localize the mouth region and estimate image-space proximity."),
        ("cap-red", "icon-red", "🎙️", "Speech Warn Alerts", "Generates real-time spoken MP3 notifications via gTTS whenever a hazardous object nears the mouth."),
        ("cap-violet", "icon-violet", "📐", "Rule-Based Risk Engine", "Computes pixel distance d = √((x₂−x₁)² + (y₂−y₁)²) against your configurable warning threshold."),
    ]
    for col, (card_cls, icon_cls, icon, title, desc) in zip((c1, c2, c3, c4), cards):
        with col:
            st.markdown(
                f"""
                <div class="cap-card {card_cls}">
                    <div class="cap-icon-box {icon_cls}">{icon}</div>
                    <div class="cap-title">{title}</div>
                    <div class="cap-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_hud_card(
    status_label,
    banner_class,
    alert_headline,
    confidence_threshold,
    warning_distance,
    num_objects,
    num_hands,
    num_tracks,
    closest_px,
    fps=None,
):
    """Render dark floating-style HUD card matching reference Image 1."""
    dist_str = f"{closest_px:.1f} px" if closest_px is not None else "N/A"
    fps_str = f"{fps:.1f} fps" if fps is not None else "Single Frame"

    st.markdown(
        f"""
        <div class="hud-box">
            <div class="{banner_class}">{html.escape(alert_headline)}</div>
            <div class="hud-row"><span class="hud-k">Safety Status</span><span class="hud-v">{html.escape(status_label)}</span></div>
            <div class="hud-row"><span class="hud-k">Stream Rate</span><span class="hud-v">{fps_str}</span></div>
            <div class="hud-row"><span class="hud-k">Model Confidence</span><span class="hud-v">{confidence_threshold:.0%}</span></div>
            <div class="hud-row"><span class="hud-k">Warning Radius</span><span class="hud-v">{warning_distance} px</span></div>
            <div class="hud-row"><span class="hud-k">Detected Objects</span><span class="hud-v">{num_objects}</span></div>
            <div class="hud-row"><span class="hud-k">Tracked IDs</span><span class="hud-v">{num_tracks}</span></div>
            <div class="hud-row"><span class="hud-k">Detected Hands</span><span class="hud-v">{num_hands}</span></div>
            <div class="hud-row"><span class="hud-k">Closest Proximity</span><span class="hud-v">{dist_str}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(status_label, tone_class, num_objects, num_hands, min_dist, fps=None):
    """Render 4 styled KPI cards."""
    c1, c2, c3, c4 = st.columns(4)
    dist_text = f"{min_dist:.1f} px" if min_dist is not None else "N/A"
    sub = f"FPS: {fps:.1f}" if fps is not None else "Proximity status"

    items = [
        (c1, tone_class, "Safety Status", status_label, sub),
        (c2, "", "Objects Detected", str(num_objects), "SSD MobileNet V2"),
        (c3, "", "Hands Tracked", str(num_hands), "MediaPipe 21-point"),
        (c4, "", "Closest to Mouth", dist_text, "Pixel distance"),
    ]
    for col, cls, label, val, caption in items:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card {cls}">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def play_voice_alert(alert_manager, alerts, enable_voice=True, autoplay=True):
    """Generate and render gTTS MP3 audio player for the top alert if enabled."""
    if not enable_voice or not alerts or alert_manager is None:
        return

    message = alerts[0].get("message", "")
    if not message:
        return

    tts_cache = st.session_state.setdefault("tts_audio_cache", {})
    if message not in tts_cache:
        audio_bytes = alert_manager.generate_voice_alert(message)
        if audio_bytes:
            tts_cache[message] = audio_bytes

    audio_bytes = tts_cache.get(message)
    if audio_bytes:
        st.caption("🔊 gTTS Voice Alert")
        st.audio(audio_bytes, format="audio/mp3", autoplay=autoplay)


def render_system_logs(logs):
    """Render monospace terminal-style System Logs & Warning History box (Image 1)."""
    st.subheader("System Logs & Warning History")
    if not logs:
        st.markdown(
            "<div class='system-log-box'><span class='log-ts'>[STANDBY]</span> "
            "<span class='log-info'>System initialized. Waiting for camera stream, image, or video input...</span></div>",
            unsafe_allow_html=True,
        )
        return

    lines = []
    for entry in logs[:40]:
        ts = html.escape(str(entry.get("ts", "")))
        lvl = str(entry.get("level", "INFO")).upper()
        msg = html.escape(str(entry.get("message", "")))
        if lvl == "HIGH":
            cls = "log-high"
            tag = "CRITICAL"
        elif lvl in ("MEDIUM", "CAUTION"):
            cls = "log-med"
            tag = "WARNING"
        else:
            cls = "log-info"
            tag = lvl
        lines.append(f"<div><span class='log-ts'>{ts}:</span> <span class='{cls}'>[{tag}]</span> {msg}</div>")

    st.markdown(f"<div class='system-log-box'>{''.join(lines)}</div>", unsafe_allow_html=True)


def render_analytics_charts(alert_history, proximity_history, warning_distance):
    """Render Alert Frequency Over Time & Object Proximity History charts (Image 1)."""
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown("**Alert Frequency Over Time**")
        if alert_history:
            df_alerts = pd.DataFrame(alert_history)
            grouped = (
                df_alerts.groupby(["Timestamp", "Level"], as_index=False)
                .size()
                .rename(columns={"size": "Alerts"})
            )
            chart = (
                alt.Chart(grouped)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Timestamp:N", title="Time", sort=None),
                    y=alt.Y("Alerts:Q", title="Alert Count"),
                    color=alt.Color(
                        "Level:N",
                        scale=alt.Scale(
                            domain=["HIGH", "MEDIUM", "UNKNOWN"],
                            range=["#e11d48", "#ec4899", "#0ea5e9"],
                        ),
                    ),
                    tooltip=["Timestamp", "Level", "Alerts"],
                )
                .properties(height=230)
            )
            st.altair_chart(chart, width="stretch")
        else:
            st.info("No alert events yet — frequency chart populates when warnings trigger.")

    with c2:
        st.markdown("**Object Proximity History (px)**")
        if proximity_history:
            df_prox = pd.DataFrame(proximity_history)
            line = (
                alt.Chart(df_prox)
                .mark_line(point=True, color="#ec4899", strokeWidth=2.5)
                .encode(
                    x=alt.X("Step:Q", title="Analyzed Frame #"),
                    y=alt.Y("Distance (px):Q", title="Distance to Mouth (px)"),
                    tooltip=["Time", "Object", "Distance (px)", "Risk"],
                )
            )
            threshold_rule = (
                alt.Chart(pd.DataFrame({"y": [warning_distance]}))
                .mark_rule(color="#e11d48", strokeDash=[6, 4], strokeWidth=2)
                .encode(y="y:Q")
            )
            st.altair_chart((line + threshold_rule).properties(height=230), width="stretch")
        else:
            st.info("No mouth-to-object measurements recorded yet.")


def render_disclaimer():
    """Render bottom safety statement."""
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Safety Statement:</strong> BabyGuard AI is an experimental computer-vision assistance prototype.
            It relies on pretrained COCO categories and image-space pixel proximity, cannot detect choking or swallowing,
            and must never replace direct adult supervision.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_coco_specs_table():
    """Render the 19 COCO classes table."""
    coco_df = pd.DataFrame(
        [{"Class ID": k, "COCO Label": v} for k, v in COCO_LABELS.items()]
    )
    st.dataframe(coco_df, width="stretch", hide_index=True, height=260)
