"""In-process plugins of the policy runtime, on the host oeh-plugins provides.

`registry.py` lists the manifests; this module binds the host to oeh_policy's event table and exposes the planner-plugins
API (docs/planner-plugins.md) as module functions, so a caller writes `plugins.service(cfg, name)` whichever package the
host lives in. `explain(value)` (effective.py; `python -m oeh_policy.plugins explain <config.json>`) is the effective-
configuration snapshot (docs/plugin-protocol.md R5.10).
"""
from oeh_plugins import BAIL, COLLECT, EMIT, WATERFALL, Host, Manifest

EVENTS = {
    'tool/schema': WATERFALL,      # (tool, runtime) -> tool: what the primary LLM may answer with, built by tool.schema's
                                   # steps in its step table's order (oeh_policy.decision.tool_service; the first gets None)
    'prompt/sections': COLLECT,    # (runtime) -> ((slot, text), ...): decision.prompt's sections after the base prompt,
                                   # placed by its slot table (oeh_policy.decision.prompt_service)
    'packet/build': EMIT,          # (packet, runtime): fields of a decision packet
    'motion/offered': EMIT,        # (runtime, params, rows): rows handed to the gate
    'motion/receipt': EMIT,        # (runtime, rows, result, ctx, params, source): native receipt of an admitted motion
    'native/receipt': EMIT,        # (runtime, action, state): the gate has validated one row's real receipt
    'context/framework': EMIT,     # (framework, runtime): public fields of the model's state context
    'context/views': COLLECT,      # (runtime) -> ((view, projection), ...): context.views' projections, which a Consumer
                                   # resolves by name by the definition's view table (oeh_policy.context.views_service)
    'intent/modes': COLLECT,       # () -> (order, mode, properties): a motion mode's place in the review intent schema
    'backend/after_action': EMIT,  # (backend, frame, state): one native step's post-step head image, for a backend that keeps
                                   # its own frame memory; never reaches the runtime
}

# What a module that owns a motion mode answers, for the runtime, the teacher and the review method.
MOTION_API = ('motion_decision', 'motion_rows', 'motion_guard', 'INTENT_FIELDS', 'intent_cap', 'check_intent', 'executed_fields')


def _plugins():
    from .registry import plugins
    return plugins()


def _prepare(activation, cfg):
    from .registry import adopt
    adopt(activation, cfg)


HOST = Host('oeh_policy', EVENTS, _plugins, MOTION_API, prepare=_prepare)

from . import registry  # noqa: E402
from .bundles import check_profile, compose, identity  # noqa: E402
from .effective import explain  # noqa: E402

active, provider, providers, service = HOST.active, HOST.provider, HOST.providers, HOST.service
emit, aemit, waterfall, bail, abail, collect = HOST.emit, HOST.aemit, HOST.waterfall, HOST.bail, HOST.abail, HOST.collect
query, motion, wrap_client, validate, check = HOST.query, HOST.motion, HOST.wrap_client, HOST.validate, HOST.check
activate = HOST.activate  # the lifecycle: nothing calls it implicitly; a caller that does must dispose() what it returns
snapshot = HOST.snapshot  # the host's part of a configuration's snapshot, as given; explain(value) validates and adds the origins

__all__ = ['BAIL', 'COLLECT', 'EMIT', 'WATERFALL', 'EVENTS', 'HOST', 'MOTION_API', 'Manifest', 'active', 'provider', 'providers',
           'service', 'emit', 'aemit', 'waterfall', 'bail', 'abail', 'collect', 'query', 'motion', 'wrap_client', 'validate', 'check', 'compose', 'check_profile', 'identity',
           'activate', 'snapshot', 'explain']
