
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Mouth landmark points from MediaPipe Face Mesh
MOUTH_INDICES = [
    61, 146, 91, 181, 84, 17,
    314, 405, 321, 375, 291,
    78, 95, 88, 178, 87, 14,
    317, 402, 318, 324, 308,
    13, 14
]


class FaceMouthDetector:

    def __init__(self, model_path):

        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = (
            vision.FaceLandmarker.create_from_options(options)
        )

    def detect(self, image):

        height, width, _ = image.shape

        rgb_image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        result = self.detector.detect(mp_image)

        output = image.copy()

        if not result.face_landmarks:
            return output, None

        landmarks = result.face_landmarks[0]

        # Calculate face bounding box
        face_x = [int(p.x * width) for p in landmarks]
        face_y = [int(p.y * height) for p in landmarks]

        face_box = (
            max(0, min(face_x)),
            max(0, min(face_y)),
            min(width, max(face_x)),
            min(height, max(face_y))
        )

        # Calculate mouth bounding box
        mouth_points = [
            landmarks[i] for i in MOUTH_INDICES
        ]

        mouth_x = [
            int(p.x * width) for p in mouth_points
        ]

        mouth_y = [
            int(p.y * height) for p in mouth_points
        ]

        mouth_box = (
            max(0, min(mouth_x)),
            max(0, min(mouth_y)),
            min(width, max(mouth_x)),
            min(height, max(mouth_y))
        )

        # Draw face rectangle
        x1, y1, x2, y2 = face_box

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            output,
            "Face",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Draw mouth rectangle
        mx1, my1, mx2, my2 = mouth_box

        cv2.rectangle(
            output,
            (mx1, my1),
            (mx2, my2),
            (0, 0, 255),
            2
        )

        cv2.putText(
            output,
            "Mouth",
            (mx1, max(my1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        data = {
            "face_box": face_box,
            "mouth_box": mouth_box
        }

        return output, data

    def close(self):
        self.detector.close()
