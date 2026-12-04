
import io
import time

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    gTTS = None
    GTTS_AVAILABLE = False


class AlertManager:

    def __init__(self, cooldown=3):
        self.cooldown = cooldown
        self.last_alert_time = 0

    def process_alerts(self, risk_results):

        current_time = time.time()
        alerts = []

        for result in risk_results:

            risk = result.get("risk", "UNKNOWN")
            message = result.get("message", "No information")

            if risk == "HIGH" and result.get("near_mouth", False):
                alerts.append({
                    "level": "HIGH",
                    "message": message
                })

            elif risk == "MEDIUM" and result.get("near_mouth", False):
                alerts.append({
                    "level": "MEDIUM",
                    "message": message
                })

            elif risk == "UNKNOWN" and result.get("near_mouth", False):
                alerts.append({
                    "level": "UNKNOWN",
                    "message": message
                })

        # Prevent repeated alerts every frame
        if alerts and current_time - self.last_alert_time >= self.cooldown:
            self.last_alert_time = current_time
            return alerts

        return []

    def display_alerts(self, alerts):

        if not alerts:
            print("No new alert.")
            return

        for alert in alerts:

            print(
                f"[{alert['level']} RISK] "
                f"{alert['message']}"
            )

    def generate_voice_alert(self, message, lang="en"):
        """Generate MP3 speech bytes using gTTS; returns bytes or None on failure."""
        if not GTTS_AVAILABLE or not message:
            return None

        try:
            buffer = io.BytesIO()
            speech = gTTS(text=message, lang=lang)
            speech.write_to_fp(buffer)
            buffer.seek(0)
            return buffer.getvalue()
        except Exception:
            return None
