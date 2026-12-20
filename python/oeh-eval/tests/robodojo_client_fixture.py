"""The two pinned files that fix the time RoboDojo's official client gives one policy call, as fixture trees need them.

RoboDojo ee67a14 src/eval_client/eval_env.py builds XPolicyLab's WsModelClient without request_timeout_s, and
XPolicyLab fa431ec's PolicyEvalClientConfig defaults it to 120 s. matrix compile reads both files
(oeh_eval.robodojo_emit.robodojo_request_timeout); these stand-ins keep only the structure it reads.
"""

from pathlib import Path

EVAL_ENV = '''\
# fixture: the shape of RoboDojo ee67a14 src/eval_client/eval_env.py where it builds the policy client
from client_server.ws.model_client import WsModelClient


def connect(deploy_cfg, run_id, task_name, url):
    return WsModelClient(
        url=url,
        evaluation_id=deploy_cfg.get("evaluation_id", run_id),
        trial_id=deploy_cfg.get("trial_id", f"{task_name}-{run_id}"),
        action_case_id=deploy_cfg.get("action_case_id", f"{task_name}_case"),
        repeat_index=deploy_cfg.get("repeat_index"),
        ws_ping_interval_s=deploy_cfg.get("ws_ping_interval_s", 20.0),
        ws_ping_timeout_s=deploy_cfg.get("ws_ping_timeout_s", 20.0),
    )
'''

CLIENT = '''\
# fixture: the shape of XPolicyLab fa431ec client_server/ws/protocol/client.py's client config
from dataclasses import dataclass


@dataclass
class PolicyEvalClientConfig:
    url: str
    evaluation_id: str
    request_timeout_s: float = 120.0
'''


def write_client_sources(robo: Path, xpl: Path, *, eval_env: str = EVAL_ENV, client: str = CLIENT) -> None:
    for path, text in ((robo / "src/eval_client/eval_env.py", eval_env),
                       (xpl / "client_server/ws/protocol/client.py", client)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
