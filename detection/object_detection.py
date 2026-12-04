
import cv2
import tensorflow as tf
import tensorflow_hub as hub

MODEL_URL = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"

COCO_LABELS = {
    1: "person",
    44: "bottle",
    47: "cup",
    50: "spoon",
    51: "bowl",
    52: "banana",
    53: "apple",
    54: "sandwich",
    55: "orange",
    56: "broccoli",
    57: "carrot",
    58: "hot dog",
    59: "pizza",
    60: "donut",
    61: "cake",
    77: "cell phone",
    84: "book",
    88: "teddy bear",
    90: "toothbrush"
}


def load_detector():
    model = hub.load(MODEL_URL)

    signatures = model.signatures

    if "serving_default" in signatures:
        return signatures["serving_default"]
    elif "default" in signatures:
        return signatures["default"]
    elif signatures:
        return signatures[list(signatures.keys())[0]]

    raise RuntimeError("No TensorFlow model signature found")


def detect_objects(image, detector, threshold=0.40):

    if image is None:
        raise ValueError("Input image is empty.")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    tensor = tf.convert_to_tensor(rgb, dtype=tf.uint8)
    tensor = tensor[tf.newaxis, ...]

    outputs = detector(tensor)

    boxes = outputs["detection_boxes"].numpy()[0]
    classes = outputs["detection_classes"].numpy()[0].astype(int)
    scores = outputs["detection_scores"].numpy()[0]

    height, width = image.shape[:2]

    result = image.copy()
    detections = []

    for box, class_id, score in zip(boxes, classes, scores):

        if score < threshold:
            continue

        y1, x1, y2, x2 = box

        x1 = int(x1 * width)
        y1 = int(y1 * height)
        x2 = int(x2 * width)
        y2 = int(y2 * height)

        label = COCO_LABELS.get(class_id, f"class_{class_id}")

        detections.append({
            "label": label,
            "confidence": float(score),
            "box": (x1, y1, x2, y2)
        })

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            f"{label}: {score:.2f}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return result, detections
