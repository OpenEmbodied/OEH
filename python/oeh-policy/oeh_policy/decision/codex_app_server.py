"""Provider of the Service Definition `decision.transport` (oeh_policy.decision.transport_service): the Codex app-server, the
user's ChatGPT/Codex logins instead of an API key. Row `decision.transport.codex_app_server`.

Function form (docs/plugin-protocol.md R1.8). The transport itself stays in oeh_policy.codex_teacher (one persistent Codex
thread per episode; that module is imported directly by the runtime, the entry points and the brain bridge as before). This
module is what the registry resolves: the transport's capabilities, and the client and the conversation that
teacher.make_client and teacher.make_conversation built in their `codex_app_server` branches, built the same way, so the
request bytes are the same. codex_teacher is imported when a client or a conversation is built, never when the registry is
read.

The flat key `review.teacher.api` selects the transport, as before: it is in every frozen configuration and its hash. The
row lowers to no key; it records the transport in `plugins.composed`, and a row naming a transport the flat key does not
select is refused before start.
"""
from .transport_service import ROW_PREFIX

NAME = "codex_app_server"
ROW = ROW_PREFIX + NAME

CAPABILITIES = {
    "method": "teacher_codex",
    "credential": "codex_accounts_file",  # a file listing Codex login directories (CODEX_HOME), never the logins
    "default_base_url": None,  # the app-server finds its endpoint itself; the block keeps TEACHER_DEFAULTS' base_url
    "requires_base_url": False,
    "effort_scale": "openai",
    "billed_per_token": False,  # the user's subscription quota: no prices
    "brain_channel": True,  # oeh-brain's brain-teacher lane drives a Codex app-server (crates/oeh-brain teacher/)
    "token_budget": True,
    "bounded_input": True,
    "exact_replay_retry": True,  # a retried turn resends the exact input on the same thread
    "pending_image_packets": True,
    "unbounded_timeout": True,  # a turn may run without a request timeout (python channel)
    "prestart": True,  # codex_teacher.prestart: the app-server starts with the policy server, before the prompt exists
    "thread_history": True,  # Codex keeps the thread: a context reset is the client's reset_context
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
    """A composed row records the transport the flat key selects: refused when `review.teacher.api` names another one (or
    none, which is the default transport), so a row never reads as a switch that did nothing. No row, nothing checked."""
    spec = cfg.get("plugins")
    if not (isinstance(spec, dict) and ROW in spec.get("composed", ())):
        return
    if not enabled(cfg):
        teacher = _teacher(cfg)
        named = teacher.get("api") if teacher is not None and "api" in teacher else None
        raise ValueError(f"plugin {ROW} records the review teacher's transport, but review.teacher.api is {named!r}: "
                         f"set review.teacher.api to {NAME!r} or drop the row")


def client(cfg, runtime, prompt, tool):
    """The Codex app-server client of one episode: its working directory is the attempt's teacher/ directory, its
    instructions the runtime's prompt. `tool` is not used: the turn schema comes from the conversation's tool."""
    from ..codex_teacher import CodexClient
    directory = runtime.output / "teacher"
    directory.mkdir(parents=True, exist_ok=True)
    return CodexClient(cfg, workdir=directory, prompt=prompt())


def conversation(cfg, episode_id, prompt, tool, views):
    """The Codex conversation: its first text names the `views` camera views every packet carries."""
    from ..codex_teacher import CodexConversation
    return CodexConversation(cfg, episode_id, prompt, tool, views)
