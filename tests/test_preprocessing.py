import pandas as pd

from src.data.preprocessing import load_split, split_dataset


def test_split_is_complete_and_disjoint(tmp_path, sample_frame):
    paths = split_dataset(sample_frame, tmp_path / "splits")
    assert set(paths) == {"train", "validation", "test"}
    assert sum(len(pd.read_csv(path)) for path in paths.values()) == len(sample_frame)


def test_load_split_separates_target(tmp_path, sample_frame):
    path = tmp_path / "train.csv"
    sample_frame.to_csv(path, index=False)
    features, target = load_split(path)
    assert "MedHouseVal" not in features.columns
    assert len(features) == len(target)
