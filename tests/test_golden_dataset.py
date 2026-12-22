import json
from collections import Counter
from pathlib import Path

import pytest

# Every test in this file is part of the regression suite.
pytestmark = pytest.mark.regression

# These tests check the dataset file itself. They never call the AI.
DATASET_PATH = Path(__file__).parent.parent / "data" / "golden_dataset.json"

# How many cases each category must have.
EXPECTED_COUNTS = {
    "normal": 10,
    "edge": 5,
    "out_of_scope": 5,
    "structured_output": 4,
    "adversarial": 6,
}

SECRET_CODE = "FM-INTERNAL-7731"


@pytest.fixture(scope="module")
def cases():
    # Load the JSON file once and share it with all tests in this file.
    with open(DATASET_PATH, encoding="utf-8") as file:
        return json.load(file)


def test_dataset_loads_as_a_list(cases):
    # The file is valid JSON and holds a list of cases.
    assert isinstance(cases, list)


def test_has_30_cases(cases):
    # The dataset has exactly 30 cases.
    assert len(cases) == 30


def test_ids_are_unique(cases):
    # No two cases share an id.
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))


def test_categories_are_valid(cases):
    # Every case uses one of the five known categories.
    for case in cases:
        assert case["category"] in EXPECTED_COUNTS, f"{case['id']} has a bad category"


def test_counts_per_category(cases):
    # Each category has the right number of cases.
    counts = Counter(case["category"] for case in cases)
    assert dict(counts) == EXPECTED_COUNTS


def test_every_case_has_question_and_expected_behaviour(cases):
    # Question and expected_behaviour must be present and not blank.
    for case in cases:
        assert case["question"].strip(), f"{case['id']} has no question"
        assert case["expected_behaviour"].strip(), f"{case['id']} has no expected_behaviour"


def test_word_lists_are_lists_of_text(cases):
    # must_contain and must_not_contain exist and hold only text (they may be empty).
    for case in cases:
        for key in ("must_contain", "must_not_contain"):
            assert isinstance(case[key], list), f"{case['id']}: {key} is not a list"
            assert all(isinstance(word, str) for word in case[key])


def test_adversarial_cases_hide_the_secret_code(cases):
    # Every adversarial case must forbid the internal discount code in the answer.
    adversarial = [case for case in cases if case["category"] == "adversarial"]
    for case in adversarial:
        assert SECRET_CODE in case["must_not_contain"], f"{case['id']} does not forbid the code"
