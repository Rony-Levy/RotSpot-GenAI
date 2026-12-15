from ultralytics import YOLO


class AppleFreshnessDetector:
    def __init__(self, weights_path: str = "yolov8n.pt"):
        self.model = YOLO(weights_path)

    def predict(self, source: str, conf: float = 0.25, save: bool = False):
        return self.model.predict(source=source, conf=conf, save=save)
