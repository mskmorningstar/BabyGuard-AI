
import math

class RiskAssessment:

    def __init__(self, warning_distance=150):
        self.warning_distance = warning_distance

        # Objects requiring special attention
        self.high_risk_objects = {
            "battery",
            "cell phone",
            "plastic_object",
            "small_object",
            "toy"
        }

        # Objects requiring contextual assessment
        self.medium_risk_objects = {
            "banana",
            "apple",
            "orange",
            "carrot",
            "spoon",
            "bowl",
            "bottle",
            "cup",
            "sandwich"
        }

    def calculate_distance(self, point1, point2):

        return math.sqrt(
            (point1[0] - point2[0]) ** 2 +
            (point1[1] - point2[1]) ** 2
        )

    def assess_risk(self, detections, mouth_box):

        results = []

        if mouth_box is None:
            return [{
                "risk": "UNKNOWN",
                "message": "Mouth not detected. Unable to assess proximity."
            }]

        # Mouth centre
        mx1, my1, mx2, my2 = mouth_box
        mouth_center = (
            (mx1 + mx2) // 2,
            (my1 + my2) // 2
        )

        for obj in detections:

            label = obj["label"].lower()
            x1, y1, x2, y2 = obj["box"]

            # Object centre
            object_center = (
                (x1 + x2) // 2,
                (y1 + y2) // 2
            )

            distance = self.calculate_distance(
                mouth_center,
                object_center
            )

            # Approximate image-space distance
            if label in self.high_risk_objects:

                risk = "HIGH"
                message = "Potentially hazardous object detected."

            elif label in self.medium_risk_objects:

                risk = "MEDIUM"
                message = "Object requires attention."

            else:

                risk = "UNKNOWN"
                message = "Object category is not classified."

            # Proximity increases the alert priority
            if distance <= self.warning_distance:

                if risk == "HIGH":
                    message = "WARNING: Potentially hazardous object near mouth!"

                elif risk == "MEDIUM":
                    message = "CAUTION: Object detected near mouth!"

                elif risk == "UNKNOWN":
                    message = "Unclassified object detected near mouth."

            else:
                message = "Object detected away from mouth."

            results.append({
                "object": label,
                "distance_pixels": round(distance, 2),
                "risk": risk,
                "near_mouth": distance <= self.warning_distance,
                "message": message
            })

        return results
