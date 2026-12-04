
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandDetector:

    def __init__(self, model_path):

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

    def detect(self, image):

        height, width, _ = image.shape

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        result = self.detector.detect(mp_image)

        output = image.copy()
        detected_hands = []

        for hand_index, landmarks in enumerate(
            result.hand_landmarks
        ):

            # Convert normalized coordinates to pixels
            points = [
                (
                    int(point.x * width),
                    int(point.y * height)
                )
                for point in landmarks
            ]

            # Calculate bounding box
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]

            x1 = max(0, min(xs))
            y1 = max(0, min(ys))
            x2 = min(width, max(xs))
            y2 = min(height, max(ys))

            # Draw bounding box
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

            # Draw all 21 landmarks
            for point in points:
                cv2.circle(
                    output,
                    point,
                    4,
                    (0, 255, 0),
                    -1
                )

            # Important fingertip indices
            fingertips = {
                "thumb": points[4],
                "index": points[8],
                "middle": points[12],
                "ring": points[16],
                "pinky": points[20]
            }

            # Draw fingertip labels
            for name, position in fingertips.items():

                cv2.circle(
                    output,
                    position,
                    7,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    output,
                    name,
                    (position[0] + 5, position[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 0),
                    1
                )

            detected_hands.append({
                "hand_id": hand_index,
                "landmarks": points,
                "bounding_box": (x1, y1, x2, y2),
                "fingertips": fingertips
            })

        return output, detected_hands

    def close(self):
        self.detector.close()
