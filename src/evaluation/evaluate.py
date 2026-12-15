from ultralytics import YOLO


def evaluate_model(weights_path: str, data_yaml: str = "configs/data.yaml", split: str = "val"):
    model = YOLO(weights_path)
    return model.val(data=data_yaml, split=split)
