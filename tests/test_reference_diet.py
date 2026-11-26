"""The reference diet section built from core/reference_diets.yaml."""
import pytest

from rag.personalization.reference_diet import age_range, default_reference_diet


@pytest.mark.parametrize("answer,expected", [
    ("34", (34, 34)), ("25-34", (25, 34)), ("25–34", (25, 34)), ("<18", (0, 17)), ("65+", (65, 120)),
    ("Prefer not to say", None),
])
def test_age_answers_are_read_as_ranges(answer, expected):
    assert age_range(answer) == expected


def names(profile):
    return [a["name"].split(" (")[0].split(",")[0] for a in default_reference_diet().matching_adaptations(profile)]


def test_adult_man_gets_the_general_diet_only():
    assert names({"age": "35-44", "gender": "Male"}) == []


def test_woman_of_fertile_age():
    assert names({"age": "25-34", "gender": "Female"}) == ["Women of fertile age"]


def test_teenage_girl_gets_children_girls_and_fertile_age():
    assert names({"Age": "<18", "Gender": "Female"}) == [
        "Children and adolescents", "Adolescent girls", "Women of fertile age"]


def test_oldest_survey_band_counts_as_elderly():
    assert names({"age": "65+", "gender": "Male"}) == ["Healthy elderly"]
    assert names({"age": 72}) == ["Healthy elderly"]


def test_missing_answers_skip_the_rules_that_need_them():
    assert names({"gender": "Female"}) == []
    assert names({}) == []


def test_render_always_has_the_switch_targets_and_eat_lancet():
    text = default_reference_diet().render({})
    assert "SWITCH diet for the general population" in text
    assert "Red meat: 100-200 g a week" in text
    assert "EAT-Lancet" in text
    assert "Adapted for this user" not in text
    assert "Healthy elderly" in default_reference_diet().render({"age": "65+"})
