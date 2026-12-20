"""The official OpenWAM adapter (XPolicyLab.policy.OpenWAM.model) as oeh_policy's default backend.

What this module does is what model.py did inline before the backend seam, in the same order: import the adapter and
check it is in identity_files, build the official argument mapping, check the checkpoint, normalization and source
identities, and construct the adapter (through a session of the shared service that this process leases when the launcher
names MANIFEST_ENV and ATTEMPT_ENV, plan B, or that the launcher leased when SESSION_ENV names one). The bytes the runtime
sends and receives are those of the adapter object itself, which this module hands over unchanged.
"""
from __future__ import annotations

import copy
import importlib
from pathlib import Path

from ..contracts import digest, file_digest
from ..openwam_protocol import (ATTEMPT_ENV, MANIFEST_ENV, SESSION_ENV, SessionLease, record_dir_from_env,
                               remote_xpolicylab_model)
from . import DEFAULT, selected_id

ADAPTER = "XPolicyLab.policy.OpenWAM.model"
IDENTITY_KEYS = ("ckpt_dir", "openwam_root", "openwam_deploy_config", "env_cfg_type", "action_type")
PATH_KEYS = ("ckpt_dir", "openwam_root", "openwam_deploy_config")
OEH_ONLY_KEYS = frozenset({"oeh_policy_config"})

# The entry of the runtime-config-policy.json the policy server writes through this row (oeh_policy.model hands every row's
# REPORT_ENTRY to oeh_eval.runtime_config.report_policy): the argument mapping passed to the official OpenWAM Model. The
# direct condition's official Model, which runs no backend row, reports under the same entry (runtime_config's default).
REPORT_ENTRY = "openwam_model"
# How an evaluation reaches this row's model, by `compute.serving.mode` (oeh_eval.serving.MODES), and the entry that serving
# mode's runtime-config report carries (oeh_eval.runtime_config.load expects it): an attempt's own official OpenWAM server,
# or a session of the GPU's shared service.
SERVING = {"exclusive": "openwam_server", "shared": "openwam_shared_session"}
# The rest of the row (W1 inventory L2, extraction step 3): the modules that implement OpenWAM serving beyond the adapter this
# module builds, by role. Their files stay in their packages and this row owns them: the session protocol and client
# (SessionLease, remote_xpolicylab_model, ProtocolPolicyClient), the evaluator's serving modes and lease, and the shared
# multi-session service. oeh_eval imports nothing of oeh_policy at module level, so the evaluator spells REPORT_ENTRY and the
# SERVING entries in runtime_config as well; tests/test_openwam_backend_parts.py holds both spellings equal and lists every
# module that still imports a part directly, with the lane that removes it.
PARTS = {"protocol": "oeh_policy.openwam_protocol", "serving": "oeh_eval.serving",
         "shared_service": "oeh_eval.shared_openwam"}
# The event-sidecar kinds of this row's shared serving, by role (EVENT_ROLES; module C3): oeh_policy.runtime writes them when
# the shared session's transport fails (Runtime._shared_retry_start, Runtime._shared_failed; runtime.py is frozen until lane
# G, so the kinds keep their names), and the campaign counts them by role. The evaluator spells the same table as
# oeh_eval.serving.EVENTS; tests/test_backend_events.py holds the two equal and checks that the runtime emits these kinds.
EVENTS = {"transport_retry": "shared_openwam_retry", "transport_failure": "shared_openwam_failure"}


def enabled(cfg):
    return selected_id(cfg) == DEFAULT


def validate_config(cfg):
    """No block of its own: the `openwam` block is checked where it is used, as before the seam."""


def capabilities(cfg):
    return {"chunk_steps": int(cfg["max_chunk_steps"]), "gripper_command_continuous": False,
            "keyframe_memory_client_side": False, "per_step_head_frame": False}


def launcher_arguments(frozen, launcher) -> dict:
    """The mapping handed to the official OpenWAM Model: the launcher's model_cfg with the frozen block as defaults.

    A launcher value of None counts as unset and takes the frozen value. Identity-critical fields present in both
    must agree (paths compared resolved). The result is what report_policy records, so the campaign can compare it
    with the direct condition's report field by field.
    """
    frozen = copy.deepcopy(dict(frozen or {}))
    if not frozen.get("ckpt_dir") or not frozen.get("openwam_root"):
        raise ValueError("freeze explicit OpenWAM checkpoint and source paths")
    official = dict(frozen)
    for key, value in launcher.items():
        if key in OEH_ONLY_KEYS or value is None:
            continue
        if key in IDENTITY_KEYS and key in frozen:
            if key in PATH_KEYS:
                same = str(Path(str(value)).expanduser().resolve()) == str(Path(str(frozen[key])).expanduser().resolve())
            else:
                same = str(value) == str(frozen[key])
            if not same:
                raise ValueError(f"launcher differs from frozen OpenWAM configuration: {key}")
        official[key] = value
    if _flag(official.get("allow_dummy_policy", False)):
        raise ValueError("dummy policy cannot run this experiment")
    return official


def _flag(value) -> bool:
    """XPolicyLab's launcher passes YAML/shell booleans as strings ("false"); read them the way it means them."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def official_arguments(cfg, model_cfg) -> dict:
    if model_cfg.get("action_type", "ee") != "ee":
        raise ValueError("this policy implements the official OpenWAM EE action contract")
    module = importlib.import_module(ADAPTER)
    source = str(Path(module.__file__).resolve())
    if cfg["identity_files"].get(source) != file_digest(Path(source)):
        raise ValueError("the actual imported OpenWAM adapter must be in identity_files")
    # The official OpenWAM Model receives the launcher's own model_cfg, exactly as the direct condition does
    # (parity by construction); the frozen `openwam` block supplies defaults and the identity-critical fields
    # must agree, so a launcher naming other weights, sources or robot fails before loading anything.
    official = launcher_arguments(cfg.get("openwam", {}), model_cfg)
    checkpoint = Path(official["ckpt_dir"]).resolve()
    files = {str(p.relative_to(checkpoint)): file_digest(p) for p in sorted(checkpoint.rglob("*")) if p.is_file()}
    if not files or digest(files) != cfg["checkpoint_sha256"]:
        raise ValueError("checkpoint directory identity mismatch")
    normalizer = checkpoint / "normalization_stats.npy"
    if file_digest(normalizer) != cfg["normalization_sha256"]:
        raise ValueError("normalization identity mismatch")
    source_root = Path(official["openwam_root"]).resolve()
    sources = {str(p.relative_to(source_root)): file_digest(p)
               for p in sorted((source_root / "openwam").rglob("*.py"))}
    if not sources or digest(sources) != cfg.get("openwam_source_sha256"):
        raise ValueError("OpenWAM source identity mismatch")
    return official


def build(cfg, official, model_cfg=None, *, environ=None):
    import os
    module = importlib.import_module(ADAPTER)
    environ = os.environ if environ is None else environ
    session = environ.get(SESSION_ENV)
    manifest, attempt = environ.get(MANIFEST_ENV), environ.get(ATTEMPT_ENV)
    if manifest and attempt:
        # Shared OpenWAM serving, the lease held by this process (plan B, 2026-11-03): the launcher names the
        # service manifest or pool and the attempt id; this process leases, records, and re-leases after a
        # transport failure (Runtime's review flow calls recover_session). The record is what the campaign reads.
        lease = SessionLease(Path(manifest), attempt, record_dir=record_dir_from_env())
        try:
            lease.acquire()
        except Exception as exc:  # noqa: BLE001 - no service, a full one, or one that is not the campaign's
            lease.write_record(error=f"{type(exc).__name__}: {exc}")
            raise RuntimeError(f"no shared OpenWAM session: {type(exc).__name__}: {exc}") from exc
        lease.write_record()
        print(f"[OpenWAM] leased shared session {lease.ack['session']} at "
              f"{lease.address} (service {lease.ack['service_id']}, "
              f"{lease.ack['open_sessions']} open)", flush=True)
        return remote_xpolicylab_model(module.Model)(official, lease=lease)
    if session:
        # Shared OpenWAM serving: the same official adapter, its engine a session of the GPU's shared service
        # that the attempt's launcher leased (oeh_eval.robodojo_launch before 2026-11-03).
        return remote_xpolicylab_model(module.Model)(official, session)
    return module.Model(official)
