"""Vibrant pink, sky-blue, and coral-red design system CSS for BabyGuard AI."""

DASHBOARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #fff5f8 0%, #f0f9ff 48%, #fff1f2 100%);
}

.block-container {
    padding-top: 1.05rem;
    padding-bottom: 2.5rem;
    max-width: 1400px;
}

/* Top Navigation Shell — Sky Blue -> Pink -> Red Gradient */
.bg-navbar {
    background: linear-gradient(95deg, #0284c7 0%, #db2777 52%, #e11d48 100%);
    color: #ffffff;
    padding: 0.78rem 1.35rem;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.9rem;
    border: 1px solid rgba(255, 255, 255, 0.28);
    box-shadow: 0 10px 26px rgba(219, 39, 119, 0.22);
}
.bg-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    font-size: 1.2rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.015em;
}
.bg-brand-sub {
    font-size: 0.75rem;
    font-weight: 700;
    color: #ffffff;
    background: rgba(255, 255, 255, 0.2);
    border: 1px solid rgba(255, 255, 255, 0.36);
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
}

/* Live Status Pill */
.live-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.live-pill-active {
    background: rgba(16, 185, 129, 0.28);
    color: #ecfdf5;
    border: 1px solid rgba(167, 243, 208, 0.65);
}
.live-pill-standby {
    background: rgba(255, 255, 255, 0.22);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.42);
}
.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #34d399;
    animation: bg-pulse 1.5s infinite;
}
@keyframes bg-pulse {
    0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.8); }
    70% { box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }
    100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
}

/* Colourful Hero Canvas — Sky Blue, Pink & Coral-Red */
.hero-canvas {
    background:
        radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.42), transparent 42%),
        radial-gradient(circle at 86% 22%, rgba(244, 114, 182, 0.45), transparent 44%),
        radial-gradient(circle at 60% 90%, rgba(251, 113, 133, 0.36), transparent 45%),
        linear-gradient(135deg, #0369a1 0%, #be185d 54%, #dc2626 100%);
    border-radius: 20px;
    padding: 1.9rem 2rem;
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.24);
    box-shadow: 0 18px 40px rgba(190, 24, 93, 0.24);
    margin-bottom: 1.15rem;
}
.hero-kicker {
    display: inline-block;
    background: rgba(255, 255, 255, 0.2);
    border: 1px solid rgba(255, 255, 255, 0.35);
    color: #fff1f2;
    padding: 0.22rem 0.72rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.65rem;
}
.hero-title {
    font-size: 2.55rem;
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -0.03em;
    color: #ffffff;
    margin: 0 0 0.55rem 0;
}
.hero-accent {
    background: linear-gradient(90deg, #7dd3fc 0%, #fbcfe8 55%, #fecdd3 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-subtitle {
    font-size: 1.02rem;
    color: #f8fafc;
    line-height: 1.52;
    margin-bottom: 1.15rem;
    max-width: 630px;
}

/* Colourful Decorative Pills Row */
.hero-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 1.15rem;
}
.chip-sky {
    background: rgba(56, 189, 248, 0.25);
    border: 1px solid rgba(125, 211, 252, 0.65);
    color: #f0f9ff;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}
.chip-pink {
    background: rgba(244, 114, 182, 0.28);
    border: 1px solid rgba(249, 168, 212, 0.7);
    color: #fdf2f8;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}
.chip-red {
    background: rgba(251, 113, 133, 0.28);
    border: 1px solid rgba(253, 164, 175, 0.72);
    color: #fff1f2;
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}

/* 3 Feature Cards inside Hero */
.hero-feature-card {
    background: rgba(15, 23, 42, 0.34);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 14px;
    padding: 0.95rem 1rem;
    height: 100%;
    backdrop-filter: blur(10px);
}
.hf-sky { border-top: 3px solid #38bdf8; }
.hf-pink { border-top: 3px solid #f472b6; }
.hf-red { border-top: 3px solid #fb7185; }

.hero-feature-icon {
    font-size: 1.55rem;
    margin-bottom: 0.4rem;
}
.hero-feature-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 0.28rem;
}
.hero-feature-desc {
    font-size: 0.79rem;
    color: #f1f5f9;
    line-height: 1.42;
}

/* Colourful Get-Started Box */
.glass-panel {
    background: linear-gradient(155deg, rgba(14, 116, 144, 0.92) 0%, rgba(157, 23, 77, 0.9) 62%, rgba(190, 18, 60, 0.92) 100%);
    border: 1px solid rgba(251, 207, 232, 0.45);
    border-radius: 18px;
    padding: 1.2rem 1.25rem;
    color: #ffffff;
    box-shadow: 0 14px 32px rgba(190, 24, 93, 0.2);
    margin-bottom: 0.65rem;
}
.glass-panel h3 {
    margin: 0 0 0.25rem 0;
    color: #ffffff;
    font-size: 1.22rem;
    font-weight: 800;
}

/* Safe / Danger Zone Cards */
.zone-card {
    border-radius: 12px;
    padding: 0.72rem 0.9rem;
    font-weight: 700;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 0.35rem;
}
.zone-safe {
    background: linear-gradient(90deg, #e0f2fe 0%, #dcfce7 100%);
    color: #065f46;
    border: 1px solid #7dd3fc;
}
.zone-danger {
    background: linear-gradient(90deg, #fce7f3 0%, #ffe4e6 100%);
    color: #be123c;
    border: 1px solid #fda4af;
}

/* Mini Metric Tiles inside Hero */
.mini-stat {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-radius: 12px;
    padding: 0.68rem 0.75rem;
    text-align: center;
}
.mini-stat-label {
    font-size: 0.7rem;
    color: #fce7f3;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
}
.mini-stat-val-sky { font-size: 1.12rem; font-weight: 800; color: #7dd3fc; margin-top: 0.12rem; }
.mini-stat-val-pink { font-size: 1.12rem; font-weight: 800; color: #fbcfe8; margin-top: 0.12rem; }
.mini-stat-val-red { font-size: 1.12rem; font-weight: 800; color: #fecdd3; margin-top: 0.12rem; }

/* Vibrant Capability Cards */
.cap-card {
    background: #ffffff;
    border: 1px solid #f1f5f9;
    border-radius: 16px;
    padding: 1.05rem 1.1rem;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
    height: 100%;
}
.cap-sky { border-top: 4px solid #0ea5e9; background: linear-gradient(180deg, #f0f9ff 0%, #ffffff 42%); }
.cap-pink { border-top: 4px solid #ec4899; background: linear-gradient(180deg, #fdf2f8 0%, #ffffff 42%); }
.cap-red { border-top: 4px solid #f43f5e; background: linear-gradient(180deg, #fff1f2 0%, #ffffff 42%); }
.cap-violet { border-top: 4px solid #8b5cf6; background: linear-gradient(180deg, #f5f3ff 0%, #ffffff 42%); }

.cap-icon-box {
    border-radius: 12px;
    padding: 0.5rem 0.72rem;
    display: inline-block;
    font-size: 1.28rem;
    margin-bottom: 0.55rem;
    font-weight: 700;
}
.icon-sky { background: #e0f2fe; color: #0369a1; }
.icon-pink { background: #fce7f3; color: #be185d; }
.icon-red { background: #ffe4e6; color: #be123c; }
.icon-violet { background: #ede9fe; color: #6d28d9; }

.cap-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.25rem;
}
.cap-desc {
    font-size: 0.81rem;
    color: #475569;
    line-height: 1.45;
}

/* Dashboard HUD Card */
.hud-box {
    background: linear-gradient(160deg, #0f172a 0%, #1e1b4b 65%, #3b0764 100%);
    color: #f8fafc;
    border-radius: 16px;
    padding: 1rem 1.1rem;
    border: 1px solid rgba(244, 114, 182, 0.28);
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.18);
    margin-bottom: 0.85rem;
}
.hud-banner-critical {
    background: linear-gradient(135deg, #e11d48 0%, #dc2626 100%);
    color: #ffffff;
    padding: 0.8rem 0.95rem;
    border-radius: 10px;
    font-weight: 700;
    font-size: 0.88rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 4px 12px rgba(225, 29, 72, 0.35);
}
.hud-banner-caution {
    background: linear-gradient(135deg, #ec4899 0%, #f59e0b 100%);
    color: #ffffff;
    padding: 0.8rem 0.95rem;
    border-radius: 10px;
    font-weight: 700;
    font-size: 0.88rem;
    margin-bottom: 0.8rem;
}
.hud-banner-safe {
    background: linear-gradient(135deg, #0284c7 0%, #10b981 100%);
    color: #ffffff;
    padding: 0.8rem 0.95rem;
    border-radius: 10px;
    font-weight: 700;
    font-size: 0.88rem;
    margin-bottom: 0.8rem;
}
.hud-row {
    display: flex;
    justify-content: space-between;
    padding: 0.34rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    font-size: 0.84rem;
}
.hud-row:last-child { border-bottom: none; }
.hud-k { color: #cbd5e1; }
.hud-v { color: #f8fafc; font-weight: 700; font-family: 'JetBrains Mono', monospace; }

/* System Logs & Warning History Terminal Box */
.system-log-box {
    background: #ffffff;
    border: 1px solid #fbcfe8;
    border-left: 4px solid #ec4899;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    line-height: 1.65;
    max-height: 210px;
    overflow-y: auto;
    color: #1e293b;
    box-shadow: 0 4px 14px rgba(236, 72, 153, 0.06);
}
.log-ts { color: #64748b; }
.log-high { color: #e11d48; font-weight: 700; }
.log-med { color: #db2777; font-weight: 700; }
.log-info { color: #0284c7; font-weight: 600; }

/* KPI Cards */
.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 0.85rem 1rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    border-top: 4px solid #0ea5e9;
    margin-bottom: 0.7rem;
}
.kpi-safe { border-top-color: #10b981; }
.kpi-caution { border-top-color: #ec4899; }
.kpi-danger { border-top-color: #e11d48; background: #fff1f2; }
.kpi-neutral { border-top-color: #38bdf8; }
.kpi-label {
    font-size: 0.73rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
}
.kpi-value {
    font-size: 1.4rem;
    font-weight: 800;
    color: #0f172a;
    margin-top: 0.15rem;
}
.kpi-sub {
    font-size: 0.76rem;
    color: #475569;
    margin-top: 0.15rem;
}

/* Disclaimer Footer */
.disclaimer-box {
    background: linear-gradient(90deg, #fdf2f8 0%, #f0f9ff 50%, #fff1f2 100%);
    border-left: 4px solid #ec4899;
    padding: 0.72rem 1rem;
    border-radius: 10px;
    font-size: 0.84rem;
    color: #334155;
    margin-top: 0.85rem;
    border: 1px solid #fbcfe8;
}
</style>
"""
