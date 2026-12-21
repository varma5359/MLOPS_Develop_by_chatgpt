import numpy as np
import pandas as pd
import pytest

from src.data.ingestion import TARGET_COLUMN


@pytest.fixture
def sample_frame():
    rng = np.random.default_rng(7)
    size = 120
    frame = pd.DataFrame({
        "MedInc": rng.uniform(1, 10, size),
        "HouseAge": rng.uniform(1, 50, size),
        "AveRooms": rng.uniform(2, 8, size),
        "AveBedrms": rng.uniform(0.5, 2, size),
        "Population": rng.uniform(100, 3000, size),
        "AveOccup": rng.uniform(1, 6, size),
        "Latitude": rng.uniform(33, 41, size),
        "Longitude": rng.uniform(-124, -115, size),
    })
    frame[TARGET_COLUMN] = 0.3 * frame["MedInc"] + 0.02 * frame["HouseAge"]
    return frame
