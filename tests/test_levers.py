"""Levers are split by sign: a scenario that raises emissions is never listed as cutting them."""
from rag.personalization.switchquest_source import SwitchQuestSource


def _src():
    src = SwitchQuestSource.__new__(SwitchQuestSource)
    return src


CARD = {"levers": [
    {"label": "Halve red meat, replaced by legumes", "effect_pct": -24.1, "interval_5_95": [-30.2, -17.0]},
    {"label": "Eat 25% less dairy", "effect_pct": -4.2, "interval_5_95": [-5.9, -2.9]},
    {"label": "Raise fruit and vegetables to the sample average", "effect_pct": 8.0, "interval_5_95": [5.0, 11.0]},
    {"label": "Something negligible", "effect_pct": 0.2, "interval_5_95": [0.1, 0.3]},
]}


def test_levers_are_split_by_sign():
    cut, cost = _src()._render_levers(CARD)
    assert "Halve red meat" in cut and "Eat 25% less dairy" in cut
    assert "fruit and vegetables" not in cut
    assert cost == ("- Raise fruit and vegetables to the sample average: +8% of the cluster's estimated "
                    "emissions (5-95%: +5% to +11%)")
    assert "negligible" not in cut + cost


def test_formatting_matches_switchquest():
    cut, _ = _src()._render_levers(CARD)
    assert "-24% of the cluster's estimated emissions (5-95%: -30% to -17%)" in cut
    assert "-4.2% of the cluster's estimated emissions (5-95%: -5.9% to -2.9%)" in cut
