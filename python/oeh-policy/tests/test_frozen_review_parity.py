"""The review mode's every_chunk method as the phase-1 formal passes froze it (9c5bbac: T1 and the replication).

A formal round on a later commit is comparable to those passes only if the method the teacher sees and the bounds its
answers meet are the same. These values were computed on 9c5bbac; a change to any of them is a change of method and
must be made on purpose (update the value here, and say so in the round's protocol), never in passing.
Code that only adds other schedules (OEH hybrid v4's on_stall) must leave every value below as it is.
"""
import json
from pathlib import Path

from oeh_policy import review, teacher
from oeh_policy.contracts import digest, file_digest, validate_review

TEMPLATE = Path(__file__).resolve().parents[1] / "examples" / "openwam-review.template.json"

FROZEN_TEMPLATE_SHA256 = "dd31e2858fb9ba6717301979626fb7febfaa8964dbc5952b6b20571c22222a6f"
FROZEN_REVIEW_SHA256 = "f28968b2eafc54f7063e2e48bc5551c6c3967d9d190878b2e78f7aaf31289958"
FROZEN_PROMPT = {
    "files": {
        "SKILL.md": "502b1f6c5552f27a8513b437de6fcedcf4c245cfe421c23312ce7d660446e381",
        "gate_prompt.md": "120ed1f4f6a00cfe01bef94e9e114895484bfe8ce747c486d9d408fd76f603ea",
        "task_context.json": "2d1688adbfd4519d5922c954a7ee5289dfa88b92096ffeb1a8e6b04875975b46",
        "teacher_context.md": "71641d9b3803409aaad5fa38b6908d59d5c522f9eb90b37a4af6ebbde1020106",
    },
    "prompt_sha256": "6251b779448beba7e46e6591e91b23d2af5ce20aa4c7d262b1871fdbb357a0c2",
    "tool_sha256": "3bc76aeeec703eddbf6115ced9c4ec8af145057df30829c245bcfa159420a5b1",
}
# Original phase-1 prompt pin above is preserved as historical provenance.
# Current profile intentionally changes recovery/budget instructions; see067/068.
# 090 refreshes a stale current pin to the already-committed SKILL/context bytes;
# the audit proves those source files did not change in090. Phase-1 pin stays intact.
PRE_ALL_TASK_HOME_PROMPT = {
    "files": {
        "SKILL.md": "2eeb0ac0ed125bd0f73d296042210ea78d3fe686a68f2935fd1b6edac95e0101",
        "gate_prompt.md": "bb4daf848208fc8c30855ef76d3dc25bcdd7ffaaa4657b459579f2c70595e4b7",
        "teacher_context.md": "390daaac9f7b29fb5efec2806bd529bdf82907ebf6fa94734fb0c0d22af440f0",
        "task_context.json": "2d1688adbfd4519d5922c954a7ee5289dfa88b92096ffeb1a8e6b04875975b46"
    },
    "prompt_sha256": "b82c0454226d289d09a5461dbc93be24138ef5226a31dec8aff4b712171a9f10",
    "tool_sha256": "3bc76aeeec703eddbf6115ced9c4ec8af145057df30829c245bcfa159420a5b1"
}

# 2026-10-29 explicitly changes all-task terminal planning; historical pins above
# remain intact. Exact initial-context delta is separately verified across12 profiles.
CURRENT_PROMPT = json.loads((Path(__file__).parent /
    'fixtures/review-all-task-home-prompt-identity.json').read_text())

FROZEN_LIMITS = {
    "student_max_steps": 32,
    "correction_max_steps": 5,
    "home_max_steps": 32,
    "correction_max_translation_m": 0.05,
    "correction_max_rotation_rad": 0.35,
    "row_max_translation_m": 0.02,
    "row_max_rotation_rad": 0.1,
    "home_open_threshold": 0.8,
}


def test_the_review_template_is_the_frozen_one():
    assert file_digest(TEMPLATE) == FROZEN_TEMPLATE_SHA256


def test_the_validated_review_block_is_the_frozen_one():
    cfg = validate_review(json.loads(TEMPLATE.read_text(encoding="utf-8"))["review"])
    assert "schedule" not in cfg and "on_stall" not in cfg
    assert digest(cfg) == FROZEN_REVIEW_SHA256


def test_the_teacher_sees_the_explicit_current_prompt_and_tool():
    assert teacher.prompt_identity() == CURRENT_PROMPT
    assert teacher.prompt_identity(None) == CURRENT_PROMPT


def test_the_bounds_are_the_frozen_ones():
    assert review.DEFAULT_LIMITS == FROZEN_LIMITS
