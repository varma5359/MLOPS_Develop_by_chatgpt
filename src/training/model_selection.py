import math


def select_best_model(results: dict[str, dict]) -> str:
    """Select the candidate with the lowest finite validation RMSE."""
    if not results:
        raise ValueError("No model results were provided")

    valid_scores = {}
    for name, result in results.items():
        try:
            score = float(result["validation"]["rmse"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Missing or invalid validation RMSE for {name}") from error
        if not math.isfinite(score) or score < 0:
            raise ValueError(f"Validation RMSE for {name} must be finite and non-negative")
        valid_scores[name] = score
    return min(valid_scores, key=valid_scores.get)
