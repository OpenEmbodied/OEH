"""Every shipped RoboDojo policy template freezes with `oeh-policy freeze`, exactly as fill_pilot.py does it.

Only the placeholder paths are replaced (by tmp fixtures); every other template value goes through the
validator unchanged, so a template/validator mismatch fails here instead of on the pod.
"""
import json
from pathlib import Path

import pytest

from oeh_policy.cli import freeze
from oeh_policy.contracts import digest, validate_config
from oeh_policy.escalation import FIELDS, Escalation

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TEMPLATES = sorted(EXAMPLES.glob("openwam-*.template.json"))
PLACEHOLDER_ROOTS = ("/absolute/path/to", "/workspace/")


def test_the_three_robodojo_templates_are_covered():
    assert {path.name for path in TEMPLATES} >= {f"openwam-{mode}.template.json" for mode in ("fast", "hybrid", "slow")}


def placeholders(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from placeholders(item, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from placeholders(item, f"{prefix}[{index}]")
    elif isinstance(value, str) and value.startswith(PLACEHOLDER_ROOTS):
        yield prefix


def fixtures(tmp_path):
    """The files and directories `freeze` hashes, standing in for the pod paths."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "normalization_stats.npy").write_bytes(b"synthetic normalization fixture")
    (checkpoint / "checkpoint_step_1.safetensors").write_bytes(b"synthetic weights fixture")
    source = tmp_path / "OpenWAM"
    (source / "openwam").mkdir(parents=True)
    (source / "openwam/__init__.py").write_text("# synthetic OpenWAM source\n")
    (source / "configs").mkdir()
    (source / "configs/deploy.yaml").write_text("synthetic: deploy\n")
    xpl = tmp_path / "XPolicyLab/policy/OpenWAM"
    xpl.mkdir(parents=True)
    (xpl / "model.py").write_text("# synthetic adapter\n")
    (xpl / "deploy.py").write_text("# synthetic deploy\n")
    kernel = tmp_path / "oeh"
    kernel.write_bytes(b"synthetic kernel binary fixture")
    providers = tmp_path / "providers.yaml"
    providers.write_text("providers:\n  codex: { api_mode: codex_exec, env: OEH_CODEX_HOME, program: codex }\n")
    # review-stmem: the perception environment's pod paths, which freeze hashes (python is only referenced).
    da3 = tmp_path / "DA3METRIC-LARGE"
    da3.mkdir()
    (da3 / "model.safetensors").write_bytes(b"synthetic depth weights fixture")
    sam3 = tmp_path / "sam3.pt"
    sam3.write_bytes(b"synthetic segmentation weights fixture")
    calibration = tmp_path / "robodojo-cameras.json"
    calibration.write_text(json.dumps({"cam_head": {"source": "observation", "frame_id": "env_relative_world",
                                                    "convention": "opencv", "units": "m"}}), encoding="utf-8")
    # planner: the Codex login list the review teacher rotates through.
    accounts = tmp_path / "codex-accounts.txt"
    accounts.write_text("review-1\n", encoding="utf-8")
    return {"repository": str(Path(__file__).resolve().parents[3]), "kernel": str(kernel),
            "output": str(tmp_path / "policy-runtime"),
            "identity_paths": [str(xpl / "model.py"), str(xpl / "deploy.py"), str(source / "configs/deploy.yaml")],
            "brain.providers": str(providers), "openwam.ckpt_dir": str(checkpoint),
            "openwam.openwam_root": str(source), "openwam.openwam_deploy_config": str(source / "configs/deploy.yaml"),
            "stmem.python": str(tmp_path / "envs/stmem/bin/python"), "stmem.da3_checkpoint": str(da3),
            "stmem.sam3_checkpoint": str(sam3), "stmem.calibration_file": str(calibration),
            "review.teacher.codex_accounts_file": str(accounts)}


@pytest.mark.parametrize("template_path", TEMPLATES, ids=lambda path: path.name)
def test_template_freezes_and_validates(template_path, tmp_path):
    tmp_path = tmp_path.resolve()
    template = json.loads(template_path.read_text())
    paths = fixtures(tmp_path)
    found = {key.split("[")[0] for key in placeholders(template)}
    # A new path-valued field must get a fixture here (and a fill-in in fill_pilot.py).
    assert found <= set(paths), f"unfilled placeholder paths: {sorted(found - set(paths))}"
    for key, value in paths.items():
        *blocks, name = key.split(".")
        target = template
        for block in blocks:
            target = target.get(block, {})
        if name in target:
            target[name] = value
    filled = tmp_path / template_path.name
    filled.write_text(json.dumps(template))
    frozen = tmp_path / "frozen.json"
    result = freeze(filled, frozen)
    cfg = json.loads(frozen.read_text())
    assert result["configuration_sha256"] == digest(cfg)
    assert validate_config(cfg) == cfg
    if cfg['mode'] in {'review','review-stmem'}:
        from oeh_policy.llm_contract import interaction_contract
        contract=Path(__file__).parents[1]/'oeh_policy/llm_interaction_contract.md'
        assert str(contract.resolve()) in cfg['identity_files']
        from oeh_policy.contracts import file_digest
        assert cfg['identity_files'][str(contract.resolve())]==file_digest(contract)
        assert 'you MUST supply both label and description' in interaction_contract()

    retired={'discover_every','describe_every','semantic_reasoning_effort','description_mode',
             'description_timeout_s','description_batch_size','description_queue_limit','identity_mode',
             'geometry_review_threshold','semantic'}
    def declared(actual, expected, prefix=""):
        # Defaults may be added, but every declared live field must survive freeze.
        for key,value in expected.items():
            field=prefix+key
            if field=="identity_paths" or field in paths:continue
            if prefix=="stmem." and key in retired:
                assert key not in actual
                continue
            assert key in actual,field
            if isinstance(value,dict):declared(actual[key],value,field+".")
            elif field=="review.llm_token_budget.limit":
                reference=template['review']['llm_token_budget'].get('reference_steps',700)
                assert actual[key]==value*template['native_step_limit']//reference
            else:assert actual[key]==value,field
    declared(cfg,template)
    if cfg["mode"] == "hybrid":
        assert set(cfg["escalation"]) - FIELDS == {"control_hz_source"}
        schedule = Escalation(cfg["escalation"])
        assert schedule.window == round(cfg["escalation"]["stall_window_s"] * cfg["escalation"]["control_hz"])


def test_freeze_hashes_each_checkpoint_file_version_once(tmp_path, monkeypatch):
    import oeh_policy.cli as cli
    hashed = []
    real = cli.file_digest
    monkeypatch.setattr(cli, "file_digest", lambda path: hashed.append(Path(path).name) or real(path))
    weights = tmp_path / "checkpoint_step_1.safetensors"
    weights.write_bytes(b"first")
    first = cli._checkpoint_digest(weights)
    assert cli._checkpoint_digest(weights) == first and hashed == [weights.name]
    weights.write_bytes(b"second version")  # another size: hashed again
    assert cli._checkpoint_digest(weights) != first and hashed == [weights.name] * 2
