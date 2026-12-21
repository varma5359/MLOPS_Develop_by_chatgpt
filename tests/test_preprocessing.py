import pandas as pd

from src.data.preprocessing import load_split, split_dataset


def _row_fingerprints(frame):
    return {
        tuple(round(float(value), 10) for value in row)
        for row in frame.itertuples(index=False, name=None)
    }


def test_split_is_complete_and_disjoint(tmp_path, sample_frame):
    paths = split_dataset(sample_frame, tmp_path / "splits")
    assert set(paths) == {"train", "validation", "test"}
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    assert sum(len(frame) for frame in frames.values()) == len(sample_frame)
    train_rows = _row_fingerprints(frames["train"])
    validation_rows = _row_fingerprints(frames["validation"])
    test_rows = _row_fingerprints(frames["test"])
    assert train_rows.isdisjoint(validation_rows)
    assert train_rows.isdisjoint(test_rows)
    assert validation_rows.isdisjoint(test_rows)
    assert train_rows | validation_rows | test_rows == _row_fingerprints(sample_frame)


def test_load_split_separates_target(tmp_path, sample_frame):
    path = tmp_path / "train.csv"
    sample_frame.to_csv(path, index=False)
    features, target = load_split(path)
    assert "MedHouseVal" not in features.columns
    assert len(features) == len(target)
