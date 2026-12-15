from ultralytics import YOLO


def train_model(
    data_yaml: str = "configs/data.yaml",
    weights: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "results",
    name: str = "baseline_run",
):
    model = YOLO(weights)
    return model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
    )


if __name__ == "__main__":
    train_model()
