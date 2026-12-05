# -*- coding: utf-8 -*-
import pytest

from hcaptcha_challenger.models import ChallengeTypeEnum
from hcaptcha_challenger.skills.manager import SkillManager
from hcaptcha_challenger.skills.schema import SkillRule


def test_skill_rule_homoglyph_matching():
    rule = SkillRule(triggers=["completes the pattern"], template="drag_pattern_cell.md")
    # Cyrillic 'с', 'о', 'р', 'е', 'а' substituted into ASCII words
    spoofed = "Рlасе thе sһаре tһаt соmрlеtеs tһе раttеrn"
    assert rule.matches_text(spoofed) is True


@pytest.mark.parametrize(
    "prompt, job_type, expected_substr",
    [
        (
            "Place the correct animal icon that fits the grid pattern",
            ChallengeTypeEnum.IMAGE_DRAG_SINGLE,
            "grid with one empty cell",
        ),
        (
            "Рut thе соrrесt рiесе in thе missing sроt",
            ChallengeTypeEnum.IMAGE_DRAG_SINGLE,
            "missing cutout",
        ),
        (
            "Drag the screw to the empty joint",
            ChallengeTypeEnum.IMAGE_DRAG_SINGLE,
            "empty connection point",
        ),
        (
            "Connect the pipe segments to reach the other side",
            ChallengeTypeEnum.IMAGE_DRAG_MULTI,
            "Pipe/tube connection challenge",
        ),
    ],
)
def test_skill_manager_expanded_drag_skills(prompt, job_type, expected_substr):
    sm = SkillManager()
    skill_text = sm.get_skill(prompt, job_type)
    assert expected_substr in skill_text
