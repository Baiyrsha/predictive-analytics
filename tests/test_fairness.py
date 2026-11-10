import pandas as pd

from analysis.fairness import calculate_fairness


def test_named_fairness_gaps_are_produced():
    frame = pd.DataFrame(
        {
            "income": [0, 1, 0, 1, 0, 1, 0, 1],
            "prediction": [0, 1, 0, 0, 1, 1, 0, 1],
            "sex": ["Female"] * 4 + ["Male"] * 4,
            "race": ["A", "A", "B", "B", "A", "A", "B", "B"],
        }
    )
    result = calculate_fairness(frame)
    keys = [key for key in result if "difference" in key]
    assert len(keys) == 4
    assert "by_sex" in result
    assert "by_race" in result
