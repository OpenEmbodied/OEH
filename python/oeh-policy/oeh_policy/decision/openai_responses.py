"""Provider of the Service Definition `decision.transport` (oeh_policy.decision.transport_service): the OpenAI Responses API
with the user's key file, and the definition's DEFAULT transport (a teacher block that names no transport, or one the
registry does not have, is built as this one, as before). Row `decision.transport.openai_responses`.

Function form (docs/plugin-protocol.md R1.8). The transport itself stays in oeh_policy.teacher (ResponsesClient,
Conversation): it is the code every configuration without a transport of its own runs, and teacher.py is in source_sha256
and in the freeze's identity_files while this package is in neither (R7.6 rule 5, open question 4), so moving it here would
take the default request body out of every identity record. This module is what the registry resolves: the transport's
capabilities, and the client and the conversation teacher.make_client and teacher.make_conversation built in their final,
default branch, built the same way, so the request bytes are the same. oeh_policy.teacher is imported when a client or a
conversation is built, never when the registry is read.

The flat key `review.teacher.api` selects the transport, as before: it is in every frozen configuration and its hash
(validate_review writes the default into it). The row lowers to no key; it records the transport in `plugins.composed`, and a
row naming a transport the flat key does not select is refused before start.
"""
from .transport_service import ROW_PREFIX

NAME = "openai_responses"
ROW = ROW_PREFIX + NAME

CAPABILITIES = {
    "method": "teacher_responses",
    "credential": "api_key_file",  # a private file holding the key, read at run time; the key is never in a configuration
    "default_base_url": None,  # TEACHER_DEFAULTS' base_url is OpenAI's own endpoint
    "requires_base_url": False,
    "effort_scale": "openai",
    "billed_per_token": True,  # usage rows carry a list-price estimate: prices_usd_per_million is required
    "brain_channel": False,  # oeh-brain's brain-teacher lane drives a Codex app-server only
    "token_budget": True,
    "bounded_input": True,
    "exact_replay_retry": False,  # under input_context only max_attempts 1
    "pending_image_packets": False,
    "unbounded_timeout": False,
    "prestart": False,  # the client is built when the brain is, with the runtime's prompt
    "thread_history": False,  # the whole input list is sent each call; no provider-side thread to reset
}


def _teacher(cfg):
    review = cfg.get("review") if isinstance(cfg, dict) else None
    teacher = review.get("teacher") if isinstance(review, dict) else None
    return teacher if isinstance(teacher, dict) else None


def enabled(cfg) -> bool:
    """The configuration's review teacher talks over this transport: `review.teacher.api` names it (validate_review writes
    the default into a block that names none, so every validated configuration of the default transport names it)."""
    teacher = _teacher(cfg)
    return teacher is not None and teacher.get("api") == NAME


def validate_config(cfg):
    """A composed row records the transport the flat key selects: refused when `review.teacher.api` names another one, or
    none (the row's validator runs before validate_review writes the default, so the row asks for the key spelled out), so a
    row never reads as a switch that did nothing. No row, nothing checked."""
    spec = cfg.get("plugins")
    if not (isinstance(spec, dict) and ROW in spec.get("composed", ())):
        return
    if not enabled(cfg):
        teacher = _teacher(cfg)
        named = teacher.get("api") if teacher is not None and "api" in teacher else None
        raise ValueError(f"plugin {ROW} records the review teacher's transport, but review.teacher.api is {named!r}: "
                         f"set review.teacher.api to {NAME!r} or drop the row")


def client(cfg, runtime, prompt, tool):
    """The Responses API client of one episode, with the block's key file and base_url. `prompt` and `tool` are not used:
    the instructions and the tool travel in every request body (the conversation's)."""
    from ..teacher import ResponsesClient
    return ResponsesClient(cfg)


def conversation(cfg, episode_id, prompt, tool, views):
    """The Responses conversation: the developer message is `prompt`; `views` is not used (the first packet's intro names
    the camera views, teacher.first_intro)."""
    from ..teacher import Conversation
    return Conversation(cfg, episode_id, prompt, tool)
