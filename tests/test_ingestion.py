import pandas as pd
import pytest

from src.data.ingestion import read_dataset


def test_read_dataset(tmp_path, sample_frame):
    path = tmp_path / "sample.csv"
    sample_frame.to_csv(path, index=False)
    pd.testing.assert_frame_equal(read_dataset(path), sample_frame)


def test_read_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_dataset(tmp_path / "missing.csv")
