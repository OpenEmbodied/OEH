"""Provider of the Service Definition `decision.transport` (oeh_policy.decision.transport_service): Claude Code, the user's
Claude logins instead of an API key (one persistent `claude -p` process per episode). Row `decision.transport.claude_code`.

Function form (docs/plugin-protocol.md R1.8). The transport itself stays in oeh_policy.claude_code_teacher (ClaudeCodeClient,
ClaudeCodeConversation): claude_code_teacher.py is in source_sha256 and in the freeze's identity_files while this package is
in neither (R7.6 rule 5, open question 4), so moving it here would take the Claude Code argv and turn content out of every
identity record. This module is what the registry resolves: the transport's capabilities, and the client and the
conversation the `claude_code` branches of teacher.make_client and teacher.make_conversation built, built the same way, so
the bytes the model sees are the same. oeh_policy.claude_code_teacher is imported when a client or a conversation is built,
never when the registry is read.

The flat key `review.teacher.api` selects the transport, as before: it is in every frozen configuration and its hash. The row
lowers to no key; it records the transport in `plugins.composed`, and a row naming a transport the flat key does not select
is refused before start.
"""
from .transport_service import ROW_PREFIX

NAME = "claude_code"
ROW = ROW_PREFIX + NAME

CAPABILITIES = {
    "method": "teacher_claude_code",
    "credential": "claude_accounts_file",  # a file listing Claude login directories (CLAUDE_CONFIG_DIR), never the logins
    "default_base_url": None,  # the CLI finds its endpoint itself; the block keeps TEACHER_DEFAULTS' base_url
    "requires_base_url": False,
    "effort_scale": "anthropic",  # `claude --effort`: low .. max, no none or minimal
    "billed_per_token": False,  # the user's subscription quota: no prices
    "brain_channel": False,  # oeh-brain's brain-teacher lane drives a Codex app-server only
    "token_budget": False,  # the episode LLM token monitor covers Codex and Responses only
    "bounded_input": False,  # review.teacher.input_context covers Codex and Responses only
    "exact_replay_retry": False,
    "pending_image_packets": False,
    "unbounded_timeout": False,
    "prestart": False,  # the client is built when the brain is, with the runtime's prompt (`--system-prompt`)
    "thread_history": False,  # as the LEGACY entry had it: a bounded-context reset does not ask for the client's
                              # reset_context (ClaudeCodeClient has none)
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
    """A composed row records the transport the flat key selects: refused when `review.teacher.api` names another one, or
    none, so a row never reads as a switch that did nothing. No row, nothing checked."""
    spec = cfg.get("plugins")
    if not (isinstance(spec, dict) and ROW in spec.get("composed", ())):
        return
    if not enabled(cfg):
        teacher = _teacher(cfg)
        named = teacher.get("api") if teacher is not None and "api" in teacher else None
        raise ValueError(f"plugin {ROW} records the review teacher's transport, but review.teacher.api is {named!r}: "
                         f"set review.teacher.api to {NAME!r} or drop the row")


def client(cfg, runtime, prompt, tool):
    """The Claude Code client of one episode: its working directory is the attempt's teacher/ directory, its system prompt
    the runtime's prompt (`prompt()`), its `--json-schema` the parameters of the runtime's tool (`tool()`), in that order."""
    from ..claude_code_teacher import ClaudeCodeClient
    directory = runtime.output / "teacher"
    directory.mkdir(parents=True, exist_ok=True)
    return ClaudeCodeClient(cfg, workdir=directory, prompt=prompt(), schema=tool()["parameters"])


def conversation(cfg, episode_id, prompt, tool, views):
    """The Claude Code conversation: the turn's output schema is `tool`'s parameters, and the first packet's text names the
    `views` camera views every packet carries (`claude_code_teacher.cc_intro`). `prompt` is not used: Claude Code holds
    the system prompt (the client's)."""
    from ..claude_code_teacher import ClaudeCodeConversation
    return ClaudeCodeConversation(cfg, episode_id, prompt, tool, views)
