
import sys
import os
import cv2
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from detection.object_detection import (
    detect_objects,
    load_detector
)

from detection.face_detection import FaceMouthDetector
from detection.hand_detection import HandDetector

from tracking.object_tracking import CentroidTracker
from safety.risk_assessment import RiskAssessment
from alerts.alert_manager import AlertManager


def load_vision_models():
    """Load the shared heavy computer-vision models (object, face, hand)."""
    detector = load_detector()

    face_model = FaceMouthDetector(
        os.path.join(BASE_DIR, "models", "face_landmarker.task")
    )

    hand_model = HandDetector(
        os.path.join(BASE_DIR, "models", "hand_landmarker.task")
    )

    return detector, face_model, hand_model


def initialize_system(warning_distance=150, cooldown=3):

    print("Initializing BabyGuard AI...")

    detector, face_model, hand_model = load_vision_models()

    tracker = CentroidTracker()

    risk_model = RiskAssessment(warning_distance=warning_distance)

    alert_manager = AlertManager(cooldown=cooldown)

    print("All modules initialized successfully!")

    return (
        detector,
        face_model,
        hand_model,
        tracker,
        risk_model,
        alert_manager
    )


def _draw_tracking_and_proximity(frame, tracked_objects, face_data, risks, warning_distance):
    """Annotate tracked object IDs and proximity lines between objects and mouth."""
    output = frame

    for object_id, obj in tracked_objects.items():
        cx, cy = obj["centroid"]
        x1, y1, _, _ = obj["box"]
        cv2.circle(output, (cx, cy), 4, (255, 200, 0), -1)
        cv2.putText(
            output,
            f"ID {object_id}",
            (x1, max(y1 + 18, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            2
        )

    if face_data is not None and risks:
        mx1, my1, mx2, my2 = face_data["mouth_box"]
        mouth_center = ((mx1 + mx2) // 2, (my1 + my2) // 2)

        for risk_item in risks:
            box = risk_item.get("box")
            if box is None:
                continue
            ox1, oy1, ox2, oy2 = box
            obj_center = ((ox1 + ox2) // 2, (oy1 + oy2) // 2)
            near_mouth = risk_item.get("near_mouth", False)
            risk_level = risk_item.get("risk", "UNKNOWN")

            if near_mouth:
                line_color = (0, 0, 255) if risk_level == "HIGH" else (0, 165, 255)
                cv2.line(output, mouth_center, obj_center, line_color, 2)
                mid = ((mouth_center[0] + obj_center[0]) // 2, (mouth_center[1] + obj_center[1]) // 2)
                dist = risk_item.get("distance_pixels")
                if dist is not None:
                    cv2.putText(
                        output,
                        f"{int(round(dist))}px",
                        mid,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        line_color,
                        2
                    )

    return output


def process_frame_detailed(
    frame,
    models,
    threshold=0.40,
    warning_distance=None,
    cooldown=None,
    draw_objects=True,
    draw_face=True,
    draw_hands=True,
    draw_tracking=False,
    draw_alert_banner=True,
    bypass_cooldown=False,
):
    """Run the full BabyGuard AI pipeline and return detailed telemetry."""
    (
        detector,
        face_model,
        hand_model,
        tracker,
        risk_model,
        alert_manager
    ) = models

    if warning_distance is not None:
        risk_model.warning_distance = warning_distance
    if cooldown is not None:
        alert_manager.cooldown = cooldown

    # 1. Object detection
    object_frame, detections = detect_objects(
        frame,
        detector,
        threshold=threshold
    )
    current_frame = object_frame if draw_objects else frame.copy()

    # 2. Face and mouth detection
    face_frame, face_data = face_model.detect(current_frame)
    if draw_face:
        current_frame = face_frame

    # 3. Hand detection
    hand_frame, hands = hand_model.detect(current_frame)
    if draw_hands:
        current_frame = hand_frame

    # 4. Object tracking
    tracked_objects = tracker.update(detections)

    # 5. Risk assessment
    mouth_box = face_data["mouth_box"] if face_data is not None else None
    risks = risk_model.assess_risk(detections, mouth_box)

    # Attach object bounding boxes to risk items for visualization when mouth is present
    if mouth_box is not None and len(risks) == len(detections):
        for risk_item, det in zip(risks, detections):
            risk_item["box"] = det["box"]

    # 6. Alert management
    if bypass_cooldown:
        alerts = [
            {
                "level": item.get("risk", "UNKNOWN"),
                "message": item.get("message", "No information"),
                "object": item.get("object"),
                "distance_pixels": item.get("distance_pixels"),
            }
            for item in risks
            if item.get("near_mouth", False)
        ]
    else:
        alerts = alert_manager.process_alerts(risks)

    # 7. Tracking & proximity overlays
    if draw_tracking:
        current_frame = _draw_tracking_and_proximity(
            current_frame,
            tracked_objects,
            face_data,
            risks,
            risk_model.warning_distance,
        )

    # 8. Display alert banner
    if draw_alert_banner and alerts:
        top_level = alerts[0].get("level", "HIGH")
        color = (0, 0, 255) if top_level == "HIGH" else (0, 140, 255)

        cv2.rectangle(
            current_frame,
            (0, 0),
            (current_frame.shape[1], 60),
            color,
            -1
        )

        cv2.putText(
            current_frame,
            alerts[0]["message"][:65],
            (10, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

    return {
        "frame": current_frame,
        "detections": detections,
        "face_data": face_data,
        "hands": hands,
        "tracked_objects": dict(tracked_objects),
        "risks": risks,
        "alerts": alerts,
    }


def process_frame(frame, models, threshold=0.40):
    result = process_frame_detailed(
        frame,
        models,
        threshold=threshold,
    )
    return (
        result["frame"],
        result["detections"],
        result["hands"],
        result["risks"],
        result["alerts"],
    )


def run_image(image_path, models):

    frame = cv2.imread(image_path)

    if frame is None:
        raise ValueError("Unable to read input image.")

    output, detections, hands, risks, alerts = process_frame(
        frame,
        models
    )

    print("\nDetected objects:", detections)
    print("\nDetected hands:", len(hands))
    print("\nRisk assessment:", risks)
    print("\nAlerts:", alerts)

    output_path = os.path.join(BASE_DIR, "result.jpg")

    cv2.imwrite(output_path, output)

    print("\nResult saved:", output_path)

    return output


def run_video(video_path, models):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    while True:

        success, frame = cap.read()

        if not success:
            break

        output, detections, hands, risks, alerts = process_frame(
            frame,
            models
        )

        cv2.imshow("BabyGuard AI", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        help="Path to input image"
    )

    parser.add_argument(
        "--video",
        type=str,
        help="Path to input video"
    )

    args = parser.parse_args()

    models = initialize_system()

    try:
        if args.image:
            run_image(args.image, models)

        elif args.video:
            run_video(args.video, models)

        else:
            print("Provide --image or --video input.")

    finally:
        models[1].close()
        models[2].close()
