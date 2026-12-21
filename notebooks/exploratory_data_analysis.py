"""Generate reproducible EDA summaries and figures after data ingestion."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.validation import validate_dataset


def create_eda_report(data_path: str = "data/raw/california_housing.csv") -> None:
    """Save descriptive statistics, correlations and target distribution."""
    frame = validate_dataset(pd.read_csv(data_path))
    Path("reports/evaluation").mkdir(parents=True, exist_ok=True)
    output = Path("reports/figures")
    output.mkdir(parents=True, exist_ok=True)
    frame.describe().to_csv("reports/evaluation/descriptive_statistics.csv")
    plt.figure(figsize=(10, 7))
    sns.heatmap(frame.corr(), cmap="coolwarm", center=0)
    plt.tight_layout()
    plt.savefig(output / "feature_correlations.png", dpi=150)
    plt.close()
    plt.figure(figsize=(9, 5))
    sns.histplot(frame["MedHouseVal"], kde=True)
    plt.tight_layout()
    plt.savefig(output / "target_distribution.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    create_eda_report()
