"""The "About this user" section built from core/prompt_user_fields.yaml."""
import textwrap

from rag.personalization.user_fields import UserFields, default_user_fields


def _fields(tmp_path, body):
    path = tmp_path / "fields.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return UserFields(str(path))


def test_default_config_loads_and_includes_age_gender_location():
    labels = [label for label, _ in default_user_fields().fields]
    assert {"Age", "Gender", "Country"} <= set(labels)


def test_short_names_survey_columns_and_case_are_all_accepted(tmp_path):
    uf = _fields(tmp_path, """
        fields:
          - {label: Age, keys: [age, Age]}
          - {label: Country, keys: [country, "In what country do you live?"]}
        """)
    got = dict(uf.extract({"AGE": "25-34", "In what country do you live? ": "Italy"}))
    assert got == {"Age": "25-34", "Country": "Italy"}


def test_lists_and_one_hot_multiple_choice_become_text(tmp_path):
    col = "What mainly guides your food choices? (max 2 answers)"
    uf = _fields(tmp_path, f"""
        fields:
          - {{label: Diet, keys: [diet]}}
          - {{label: Guided by, keys: ["{col}"]}}
        """)
    profile = {"diet": ["Vegetarian", "Diet for religious reasons"],
               f"{col}_OPTION_Tradition / Culture / Religion": 1,
               f"{col}_OPTION_Price": 1, f"{col}_OPTION_Taste": 0}
    got = dict(uf.extract(profile))
    assert got["Diet"] == "Vegetarian, Diet for religious reasons"
    assert got["Guided by"] == "Tradition / Culture / Religion, Price"


def test_unanswered_and_unlisted_answers_are_left_out(tmp_path):
    uf = _fields(tmp_path, """
        fields:
          - {label: Age, keys: [age]}
          - {label: Gender, keys: [gender]}
        instruction: Frame the advice.
        """)
    text = uf.render({"age": "", "gender": "Female", "income": "high"})
    assert text.splitlines() == ["About this user (their own answers):", "- Gender: Female", "Frame the advice."]
    assert uf.render({"income": "high"}) == ""


def test_long_multiple_choice_answers_are_not_cut(tmp_path):
    uf = _fields(tmp_path, """
        fields:
          - {label: Health conditions, keys: [health_conditions]}
        """)
    conditions = ["Diabetes (type 1 or 2)", "Overweight / Obesity", "Gastrointestinal disorders", "Hypertension",
                  "Eating disorders", "Celiac disease or gluten sensitivity", "Lactose intolerance", "High cholesterol"]
    text = dict(uf.extract({"health_conditions": conditions}))["Health conditions"]
    assert text.endswith("Lactose intolerance, High cholesterol")


def test_default_config_sends_food_answers_and_eating_disorder_rule():
    uf = default_user_fields()
    got = dict(uf.extract({"How often do you eat red meat (beef, lamb, pork)?": "Never", "vegetables": "Almost every day"}))
    assert got["Red meat"] == "Never" and got["Vegetables"] == "Almost every day"
    assert "eating disorder" in uf.instruction
