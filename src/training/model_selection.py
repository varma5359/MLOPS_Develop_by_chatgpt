def select_best_model(results: dict[str, dict]) -> str:
    """Select the candidate with the lowest validation RMSE."""
    if not results:
        raise ValueError("No model results were provided")
    return min(results, key=lambda name: results[name]["validation"]["rmse"])
