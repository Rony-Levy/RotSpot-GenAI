from src.data.dataset_utils import load_data_config


def test_data_config_classes():
    cfg = load_data_config("configs/data.yaml")
    assert cfg["nc"] == 2
    assert cfg["names"][0] == "Fresh Apple"
    assert cfg["names"][1] == "Rotten Apple"
