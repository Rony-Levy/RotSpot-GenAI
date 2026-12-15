from pathlib import Path
import yaml


def load_data_config(config_path: str = "configs/data.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_annotations(labels_dir: str) -> dict:
    counts = {0: 0, 1: 0}
    for label_file in Path(labels_dir).glob("*.txt"):
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                cls_id = int(parts[0])
                counts[cls_id] = counts.get(cls_id, 0) + 1
    return counts
