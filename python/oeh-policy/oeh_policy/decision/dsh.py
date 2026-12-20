"""Provider of the Service Definition `decision.transport` (oeh_policy.decision.transport_service): DeepSeek Harness (DSH)
drives the review teacher's conversation, one headless DSH process per episode, on the Codex logins. Row
`decision.transport.dsh`.

Function form (docs/plugin-protocol.md R1.8), the shape of `decision.claude_code`: the transport itself is
oeh_policy.dsh_teacher (DshClient, DshConversation), imported when a client or a conversation is built. The flat key
`review.teacher.api: dsh` selects it; the row lowers to no key.
"""
from .transport_service import ROW_PREFIX

NAME = "dsh"
ROW = ROW_PREFIX + NAME

CAPABILITIES = {
    "method": "teacher_dsh",
    "credential": "codex_accounts_file",  # the Codex login directories; DSH gets an access token per episode, never a
                                          # refresh token (oeh_policy.dsh_teacher.write_credentials)
    "default_base_url": None,
    "requires_base_url": False,
    "effort_scale": "openai",
    "billed_per_token": False,  # the logins' subscription quota
    "brain_channel": False,
    "token_budget": False,
    "bounded_input": False,
    "exact_replay_retry": False,
    "pending_image_packets": False,
    "unbounded_timeout": False,
    "prestart": False,
    "thread_history": False,  # DSH keeps the conversation; OEH resets nothing in it
}


def _teacher(cfg):
    review = cfg.get("review") if isinstance(cfg, dict) else None
    teacher = review.get("teacher") if isinstance(review, dict) else None
    return teacher if isinstance(teacher, dict) else None


def enabled(cfg) -> bool:
    """The configuration's review teacher talks over this transport: `review.teacher.api` names it."""
    teacher = _teacher(cfg)
    return teacher is not None and teacher.get("api") == NAME


def validate_config(cfg):
    """A composed row records the transport the flat key selects: refused when `review.teacher.api` names another one."""
    spec = cfg.get("plugins")
    if not (isinstance(spec, dict) and ROW in spec.get("composed", ())):
        return
    if not enabled(cfg):
        teacher = _teacher(cfg)
        named = teacher.get("api") if teacher is not None and "api" in teacher else None
        raise ValueError(f"plugin {ROW} records the review teacher's transport, but review.teacher.api is {named!r}: "
                         f"set review.teacher.api to {NAME!r} or drop the row")


def client(cfg, runtime, prompt, tool):
    """The DSH client of one episode: its working directory is the attempt's teacher/ directory; the bridge serves the
    runtime's prompt (`prompt()`) as its instructions and the runtime's tool (`tool()`) as robodojo_execute."""
    from ..dsh_teacher import DshClient
    directory = runtime.output / "teacher"
    directory.mkdir(parents=True, exist_ok=True)
    return DshClient(cfg, workdir=directory, prompt=prompt(), tool=tool())


def conversation(cfg, episode_id, prompt, tool, views):
    """The DSH conversation: the content of the next tool result. `prompt` is not used: the bridge holds it."""
    from ..dsh_teacher import DshConversation
    return DshConversation(cfg, episode_id, prompt, tool, views)
