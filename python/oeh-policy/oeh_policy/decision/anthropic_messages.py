"""Provider of the Service Definition `decision.transport` (oeh_policy.decision.transport_service): the Anthropic Messages
API with the user's key file, a Claude model in the GPT teacher's place. Row `decision.transport.anthropic_messages`.

Function form (docs/plugin-protocol.md R1.8). The transport itself stays in oeh_policy.anthropic_teacher (AnthropicClient,
AnthropicConversation): anthropic_teacher.py is in source_sha256 and in the freeze's identity_files while this package is in
neither (R7.6 rule 5, open question 4), so moving it here would take the Anthropic request body out of every identity record.
This module is what the registry resolves: the transport's capabilities, and the client and the conversation the
`anthropic_messages` branches of teacher.make_client and teacher.make_conversation built, built the same way, so the request
bytes are the same. oeh_policy.anthropic_teacher (and with it the `anthropic` SDK, imported by the client) is imported when a
client or a conversation is built, never when the registry is read.

The flat key `review.teacher.api` selects the transport, as before: it is in every frozen configuration and its hash. The row
lowers to no key; it records the transport in `plugins.composed`, and a row naming a transport the flat key does not select
is refused before start.
"""
from .transport_service import ROW_PREFIX

NAME = "anthropic_messages"
ROW = ROW_PREFIX + NAME

CAPABILITIES = {
    "method": "teacher_anthropic",
    "credential": "api_key_file",  # a private file holding the key, read at run time; the key is never in a configuration
    "default_base_url": "https://api.anthropic.com",  # validate_review writes it into a block that gives no base_url
    "requires_base_url": False,
    "effort_scale": "anthropic",  # output_config.effort with adaptive thinking: low .. max, no none or minimal
    "billed_per_token": True,  # usage rows carry a list-price estimate: prices_usd_per_million is required
    "brain_channel": False,  # oeh-brain's brain-teacher lane drives a Codex app-server only
    "token_budget": False,  # the episode LLM token monitor covers Codex and Responses only
    "bounded_input": False,  # review.teacher.input_context covers Codex and Responses only
    "exact_replay_retry": False,
    "pending_image_packets": False,
    "unbounded_timeout": False,
    "prestart": False,  # the client is built when the brain is; the prompt travels in every request body (system)
    "thread_history": False,  # the whole messages list is sent each call; no provider-side thread to reset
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
    """The Messages API client of one episode, with the block's key file and base_url (the `anthropic` SDK is imported
    here). `prompt` and `tool` are not used: the system prompt and the tool travel in every request body (the
    conversation's)."""
    from ..anthropic_teacher import AnthropicClient
    return AnthropicClient(cfg)


def conversation(cfg, episode_id, prompt, tool, views):
    """The Messages conversation: the system prompt is `prompt`, the tool `anthropic_teacher.anthropic_tool(tool)`; `views`
    is not used (the first packet's intro names the camera views, teacher.first_intro)."""
    from ..anthropic_teacher import AnthropicConversation
    return AnthropicConversation(cfg, episode_id, prompt, tool)
