
import math

class CentroidTracker:

    def __init__(self, max_distance=80, max_disappeared=10):
        self.next_object_id = 0
        self.objects = {}
        self.disappeared = {}

        self.max_distance = max_distance
        self.max_disappeared = max_disappeared

    def register(self, centroid, detection):
        object_id = self.next_object_id
        self.next_object_id += 1

        self.objects[object_id] = {
            "centroid": centroid,
            "label": detection["label"],
            "box": detection["box"],
            "confidence": detection["confidence"]
        }

        self.disappeared[object_id] = 0

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, detections):

        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1

                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            return self.objects

        input_centroids = []

        for detection in detections:
            x1, y1, x2, y2 = detection["box"]

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            input_centroids.append((cx, cy))

        if len(self.objects) == 0:
            for i, centroid in enumerate(input_centroids):
                self.register(centroid, detections[i])

        else:
            object_ids = list(self.objects.keys())
            used_detections = set()

            for object_id in object_ids:

                old_centroid = self.objects[object_id]["centroid"]

                distances = []

                for i, new_centroid in enumerate(input_centroids):

                    if i in used_detections:
                        continue

                    distance = math.dist(old_centroid, new_centroid)
                    distances.append((distance, i))

                if distances:
                    distances.sort(key=lambda x: x[0])
                    distance, detection_index = distances[0]

                    if distance < self.max_distance:
                        detection = detections[detection_index]

                        x1, y1, x2, y2 = detection["box"]
                        new_centroid = input_centroids[detection_index]

                        self.objects[object_id] = {
                            "centroid": new_centroid,
                            "label": detection["label"],
                            "box": detection["box"],
                            "confidence": detection["confidence"]
                        }

                        self.disappeared[object_id] = 0
                        used_detections.add(detection_index)

                    else:
                        self.disappeared[object_id] += 1

                else:
                    self.disappeared[object_id] += 1

                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for i, centroid in enumerate(input_centroids):
                if i not in used_detections:
                    self.register(centroid, detections[i])

        return self.objects
