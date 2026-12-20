"""The benchmark registry: one entry per benchmark OEH Eval adapts, read by every place that used to list them.

A benchmark is added here first (docs/benchmark-adapters/README.md says what each field means and the order of the
remaining steps). The evaluator reads its adapter, campaign schema, panel membership, titles and scoring from the
entry; the policy side (oeh_policy.profiles, oeh_policy.contracts) reads its embodiment profile, action space and
whether review mode is implemented for it. Pure data: no import of any adapter, so the policy runtime and the
simulator environments can read it without the evaluator's adapters on their path.

Environments: `sim_env` is the simulator environment the official loop runs in (the OEH boundary packages are
installed into it without their dependencies), `POLICY_ENV` the one OpenWAM and the OEH runtime run in for every
benchmark. `manager` says who builds it: `uv` for the environments OEH owns (``oeh-eval bench env --create``), `conda`
where the benchmark's own pinned installer requires conda (RoboDojo's scripts/install.sh hard-codes it; the LIBERO
and LIBERO-Plus setup_env.sh scripts of the pinned OpenWAM create conda environments; RoboTwin's _install.sh assumes
one). Those keep their installers, which ops/pod stages run unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

# Campaign config schemas: RoboDojo's (keyed by `benchmark`) and the explicit-adapter one (keyed by `adapter`).
CAMPAIGN_V2 = "oeh.eval.campaign.v2"
CAMPAIGN_V3 = "oeh.eval.campaign.v3"
MANAGERS = ("uv", "conda")
STATUSES = ("wired", "adapter_pending")


@dataclass(frozen=True)
class Environment:
    """A Python environment on the campaign volume ($OEH_CAMPAIGN_ROOT)."""
    variable: str                      # ops/pod/env.sh variable holding its interpreter
    path: str                          # its prefix, relative to the campaign root
    python: str                        # the interpreter version its installer pins (major.minor)
    manager: str                       # uv | conda (who builds it, see the module docstring)
    installer: str                     # the ops/pod stage that builds it
    boundary_modules: tuple[str, ...]  # what the OEH boundary imports there (oeh-eval bench check)
    requirements: str | None = None    # uv: ops/envs/<file>, the pinned requirement set (uv pip install -r)

    def __post_init__(self) -> None:
        if self.manager not in MANAGERS:
            raise ValueError(f"environment manager must be one of {MANAGERS}")
        if (self.manager == "uv") != (self.requirements is not None):
            raise ValueError("a uv environment names its requirement file; a conda one is built by its installer")


@dataclass(frozen=True)
class Benchmark:
    name: str                          # the id campaigns, panels, specs and policy configs use
    title: str                         # how tables and reports name it
    aliases: tuple[str, ...]           # other spellings accepted on input (normalized to `name`)
    embodiment: str                    # oeh_policy.profiles profile the benchmark requires
    action_space: str                  # oeh_policy.action_space native space of its official loop
    adapter: str                       # module:Class of its CampaignAdapterConfig (loaded lazily)
    campaign_schema: str
    openwam_folder: str | None         # benchmarks/<folder> of the pinned OpenWAM whose loop the adapter runs
    pins: Mapping[str, str]            # pinned source -> ops/pod/pins.env variable
    sim_env: Environment
    review: bool                       # oeh_policy review mode is implemented for it (the teacher may run)
    scored: bool                       # the native judge reports partial credit beside success
    status: str = "wired"              # adapter_pending: registered, its campaign adapter is still being written
    notes: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.campaign_schema not in (CAMPAIGN_V2, CAMPAIGN_V3) or self.status not in STATUSES:
            raise ValueError(f"{self.name}: unknown campaign schema or status")


POLICY_ENV = Environment(
    variable="OPENWAM_PY", path="envs/openwam", python="3.11", manager="conda", installer="35_openwam.sh",
    boundary_modules=("oeh_sdk", "oeh_policy.model", "oeh_policy.runtime", "oeh_eval.runtime_config"))

LIBERO_BOUNDARY = ("oeh_sdk", "oeh_eval.libero_direct", "oeh_policy.libero_eval", "oeh_policy.libero_client")

REGISTRY: dict[str, Benchmark] = {benchmark.name: benchmark for benchmark in (
    Benchmark(
        name="robodojo", title="RoboDojo", aliases=(), embodiment="dual_arm_ee16", action_space="robodojo_ee",
        adapter="oeh_eval.robodojo:RoboDojoConfig", campaign_schema=CAMPAIGN_V2, openwam_folder=None,
        pins={"robodojo": "PIN_ROBODOJO", "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="ROBODOJO_PY", path="miniconda3/envs/RoboDojo", python="3.11", manager="conda",
                            installer="10_robodojo.sh",
                            boundary_modules=("oeh_eval.direct_bridge", "oeh_eval.runtime_config",
                                              "oeh_policy.deploy")),
        review=True, scored=True),
    Benchmark(
        name="libero", title="LIBERO", aliases=(), embodiment="single_arm_eef", action_space="libero_eef10",
        adapter="oeh_eval.libero:LiberoConfig", campaign_schema=CAMPAIGN_V3, openwam_folder="libero",
        pins={"libero": "PIN_LIBERO", "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="LIBERO_PY", path="envs/libero", python="3.10", manager="conda",
                            installer="30_libero.sh", boundary_modules=LIBERO_BOUNDARY),
        review=True, scored=False),
    Benchmark(
        name="libero_plus", title="LIBERO-Plus", aliases=("libero-plus",), embodiment="single_arm_eef",
        action_space="libero_eef10", adapter="oeh_eval.libero:LiberoConfig", campaign_schema=CAMPAIGN_V3,
        openwam_folder="libero-plus", pins={"libero_plus": "PIN_LIBERO_PLUS", "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="LIBERO_PLUS_PY", path="envs/libero-plus", python="3.10", manager="conda",
                            installer="31_libero_plus.sh", boundary_modules=LIBERO_BOUNDARY),
        review=True, scored=False),
    Benchmark(
        name="robotwin", title="RoboTwin", aliases=(), embodiment="dual_arm_ee16", action_space="robotwin_ee16",
        adapter="oeh_eval.robotwin:RoboTwinConfig", campaign_schema=CAMPAIGN_V3, openwam_folder="robotwin",
        pins={"robotwin": "PIN_ROBOTWIN", "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="ROBOTWIN_PY", path="envs/robotwin", python="3.10", manager="conda",
                            installer="20_robotwin.sh",
                            boundary_modules=("oeh_sdk", "oeh_policy.runtime", "oeh_policy.robotwin_entry")),
        review=True, scored=False),
    # LIBERO-PRO (Zxy-MLlab/LIBERO-PRO) forks LIBERO 8f1084e; it is not a strict superset. The `libero` package, robot,
    # controller, requirements.txt and base-suite BDDL/init files are LIBERO's, but 13 package files differ (suite
    # registry and task map, object registration and recoloured objects, the region samplers' rotation test), and its
    # 20 perturbed suites <base>_{object,swap,env,lan,task} keep the base task names and take their BDDL/init files
    # from HF. OpenWAM ships no folder for it: its LIBERO loop runs the perturbed suites (oeh_eval.libero,
    # docs/benchmark-adapters/libero-pro.md).
    Benchmark(
        name="libero_pro", title="LIBERO-Pro", aliases=("libero-pro",), embodiment="single_arm_eef",
        action_space="libero_eef10", adapter="oeh_eval.libero:LiberoConfig", campaign_schema=CAMPAIGN_V3,
        openwam_folder="libero", pins={"libero_pro": "PIN_LIBERO_PRO", "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="LIBERO_PRO_PY", path="envs/libero-pro", python="3.10", manager="uv",
                            installer="32_libero_pro.sh", boundary_modules=LIBERO_BOUNDARY,
                            requirements="libero_pro.txt"),
        review=True, scored=False),
    # RoboCasa GR1 tabletop (NVIDIA robocasa-gr1-tabletop-tasks on robosuite 1.5.1): the GR1 humanoid with Fourier
    # hands and a waist, 24 pick-and-place tasks. OpenWAM's released client runs it (benchmarks/robocasa_gr1); its EEF33
    # fills no gripper slot, so review corrects the two arms only (docs/benchmark-adapters/robocasa_gr1.md).
    Benchmark(
        name="robocasa_gr1", title="RoboCasa GR1", aliases=("robocasa-gr1",), embodiment="gr1_eef33",
        action_space="robocasa_gr1_eef33", adapter="oeh_eval.robocasa_gr1:RoboCasaGR1Config",
        campaign_schema=CAMPAIGN_V3, openwam_folder="robocasa_gr1",
        pins={"robocasa_gr1": "PIN_ROBOCASA_GR1", "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="ROBOCASA_GR1_PY", path="envs/robocasa-gr1", python="3.10", manager="uv",
                            installer="43_robocasa_gr1.sh",
                            boundary_modules=("oeh_sdk", "oeh_policy.runtime", "oeh_policy.robocasa_gr1_entry",
                                              "oeh_eval.robocasa_gr1_client"),
                            requirements="robocasa_gr1.txt"),
        review=True, scored=False),
    # VLABench (OpenMOSS/VLABench): one Franka Panda on dm_control/MuJoCo, an absolute end-effector target per step that
    # its evaluator turns into joint targets by IK. OpenWAM's benchmarks/vlabench runs the official Evaluator in the
    # simulator environment; its evaluator also reports a progress score (docs/benchmark-adapters/vlabench.md).
    Benchmark(
        name="vlabench", title="VLABench", aliases=(), embodiment="single_arm_ee", action_space="vlabench_ee",
        adapter="oeh_eval.vlabench:VLABenchConfig", campaign_schema=CAMPAIGN_V3, openwam_folder="vlabench",
        pins={"vlabench": "PIN_VLABENCH", "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="VLABENCH_PY", path="envs/vlabench", python="3.10", manager="uv",
                            installer="40_vlabench.sh",
                            boundary_modules=("oeh_sdk", "oeh_policy.runtime", "oeh_policy.vlabench_entry",
                                              "oeh_eval.vlabench_client"),
                            requirements="vlabench.txt"),
        review=True, scored=True),
    # RoboCasa365 (robocasa a07e365, v1.0.1, on robosuite 5ce6643): one Panda arm on the Omron mobile base
    # (PandaOmron), run through the pinned OpenWAM's benchmarks/robocasa365 loop (oeh_eval.robocasa365). Its simulator
    # env is built by that folder's setup_env.sh, which creates a conda env (py3.11) at the two commits it pins.
    Benchmark(
        name="robocasa365", title="RoboCasa365", aliases=(), embodiment="mobile_arm_eef12",
        action_space="robocasa365_action12", adapter="oeh_eval.robocasa365:RoboCasa365Config",
        campaign_schema=CAMPAIGN_V3, openwam_folder="robocasa365",
        pins={"robocasa365": "PIN_ROBOCASA365", "robosuite_rc365": "PIN_ROBOSUITE_RC365", "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="ROBOCASA365_PY", path="envs/robocasa365", python="3.11", manager="conda",
                            installer="44_robocasa365.sh",
                            boundary_modules=("oeh_sdk", "oeh_policy.runtime", "oeh_policy.robocasa365_entry",
                                              "oeh_policy.robocasa365_runner", "oeh_eval.robocasa365_client")),
        review=True, scored=False),
    # EBench (InternRobotics/EBench; simulator GenManip on Isaac Sim 4.1.0). The simulator is GenManip's local
    # evaluation server (ray_eval_server.py) in its own conda env, built by its pinned installer ($GENMANIP_PY,
    # ops/pod/45_ebench.sh); the official loop is OpenWAM's released EBench bridge client, which runs in `sim_env` here:
    # the bridge env OEH owns (uv; genmanip-client's and the bridge's needs plus the OEH boundary).
    # docs/benchmark-adapters/ebench.md.
    Benchmark(
        name="ebench", title="EBench", aliases=(), embodiment="dual_arm_mobile_ee", action_space="ebench_ee",
        adapter="oeh_eval.ebench:EBenchConfig", campaign_schema=CAMPAIGN_V3, openwam_folder="ebench",
        pins={"genmanip": "PIN_GENMANIP", "ebench": "PIN_EBENCH", "genmanip_client": "PIN_GENMANIP_CLIENT",
              "xpolicylab": "PIN_XPL"},
        sim_env=Environment(variable="EBENCH_PY", path="envs/ebench", python="3.11", manager="uv",
                            installer="45_ebench.sh",
                            boundary_modules=("oeh_sdk", "oeh_policy.runtime", "oeh_policy.ebench_entry",
                                              "oeh_eval.ebench_client"),
                            requirements="ebench.txt"),
        review=True, scored=True),
)}

ALIASES = {alias: benchmark.name for benchmark in REGISTRY.values() for alias in benchmark.aliases}


def names() -> tuple[str, ...]:
    """Every registered benchmark, in registration order (the order specs compile and tables list them)."""
    return tuple(REGISTRY)


def normalize(name: object) -> str:
    """The registered id for a spelling (``libero-plus`` -> ``libero_plus``); unknown names raise."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("benchmark identity required")
    key = name.strip().lower()
    key = ALIASES.get(key, key)
    if key not in REGISTRY:
        raise ValueError(f"unknown benchmark {name!r}; registered: {list(REGISTRY)}")
    return key


def get(name: object) -> Benchmark:
    return REGISTRY[normalize(name)]


def with_embodiment(profile: str) -> tuple[str, ...]:
    """The benchmarks that require one embodiment profile."""
    return tuple(name for name, benchmark in REGISTRY.items() if benchmark.embodiment == profile)


def reviewable() -> tuple[str, ...]:
    """The benchmarks whose policy runtime implements review mode."""
    return tuple(name for name, benchmark in REGISTRY.items() if benchmark.review)
