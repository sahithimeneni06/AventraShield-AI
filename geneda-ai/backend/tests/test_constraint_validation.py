import pandas as pd
from text_to_synthetic.validators import validate_numeric_bounds

def test_numeric_bounds():
    # CASE 1: minimum=18, maximum=90
    s1 = pd.Series([10, 20, 100])
    v1 = validate_numeric_bounds(s1, minimum=18, maximum=90)
    assert v1 == 2  # 10 is <18, 100 is >90

    # CASE 2: minimum=18, maximum=None
    v2 = validate_numeric_bounds(s1, minimum=18, maximum=None)
    assert v2 == 1  # 10 is <18

    # CASE 3: minimum=None, maximum=90
    v3 = validate_numeric_bounds(s1, minimum=None, maximum=90)
    assert v3 == 1  # 100 is >90

    # CASE 4: minimum=None, maximum=None
    v4 = validate_numeric_bounds(s1, minimum=None, maximum=None)
    assert v4 == 0

    # CASE 5: numeric column with NaN
    s2 = pd.Series([10, None, 100])
    v5 = validate_numeric_bounds(s2, minimum=18, maximum=90)
    assert v5 == 2  # 10 < 18, 100 > 90, NaN ignored for comparison

    # CASE 6: categorical column with no numeric constraints
    s3 = pd.Series(["apple", "banana"])
    v6 = validate_numeric_bounds(s3, minimum=None, maximum=None)
    assert v6 == 0

    # CASE 7: datetime column with date bounds
    s4 = pd.Series(["2020-01-01", "2025-01-01"])
    # Not meant to be used for date comparison directly unless parsed,
    # but the coerce should turn them to NaN and return 0 violations.
    v7 = validate_numeric_bounds(s4, minimum=2019, maximum=2021)
    assert v7 == 0

    # CASE 8: invalid numeric strings
    s5 = pd.Series(["bad", "worse"])
    v8 = validate_numeric_bounds(s5, minimum=10, maximum=20)
    assert v8 == 0

    print("All constraint validation tests passed.")

if __name__ == "__main__":
    test_numeric_bounds()
