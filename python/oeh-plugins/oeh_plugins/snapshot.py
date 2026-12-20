"""The effective-configuration snapshot (docs/plugin-protocol.md R5.10, §12 A3): what one configuration composes, as data.

`Host.snapshot(cfg)` reads the configuration as given and runs nothing: no validator, no apply, no listener. Its fields:

    schema           oeh.plugin_snapshot.v1
    host             the binding package (oeh_policy, oeh_eval)
    rows             every registered manifest, in registry order: {id, kind, active}
    manifests        every registered manifest as an oeh.plugin_manifest.v1 document (Manifest.document, appendix A)
    services         {key: {active: [ids], registered: [ids]}} for every key a manifest provides or injects; ids in
                     registry order, so `active[0]` is what Host.service answers
    missing_injects  [{plugin, service}]: what an active plugin injects and no active plugin provides
    events           {event: {mode, listeners: [ids]}} for every event of the host's table, listeners in dispatch order

A binding adds what only it knows (oeh_policy.plugins.snapshot.explain: where each row came from, the composition record and
the identities). The snapshot refuses nothing: Host.check refuses a missing inject and a second active provider (R3.2) when
the configuration is validated, and the snapshot lists both, so a configuration that check refuses can still be explained.

Deterministic: the same configuration and registry give the same bytes (dumps sorts keys; lists keep registry order;
nothing reads a clock, the environment or a file). A row's config goes through redact() before a binding puts it in.
"""
from __future__ import annotations

import json
import re

SCHEMA = 'oeh.plugin_snapshot.v1'
# A key whose name matches has its value replaced, at any depth (R5.10). No digest of the value is kept: a digest of a short
# secret can be brute-forced. The pattern is deliberately broad (`max_output_tokens` is redacted too): too much left out of a
# diagnostic costs nothing, a leaked credential does.
SECRET = re.compile(r'(?i)(api[_-]?key|token|secret|password|passwd|authorization|credential|cookie)')
REDACTED = '<redacted>'


def redact(value):
    """A copy of `value` in which the value of every key whose name matches SECRET is '<redacted>', in nested objects and
    arrays alike. Nothing else changes."""
    if isinstance(value, dict):
        return {key: REDACTED if isinstance(key, str) and SECRET.search(key) else redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value


def build(host, cfg) -> dict:
    """Host.snapshot: the host's part, for any binding."""
    manifests = host.plugins()
    active = {plugin.id for plugin in host._active(cfg)}  # each row's enabled(cfg), once
    services = {}
    for plugin in manifests:
        for key in dict.fromkeys(plugin.provide):
            entry = services.setdefault(key, {'active': [], 'registered': []})
            entry['registered'].append(plugin.id)
            if plugin.id in active:
                entry['active'].append(plugin.id)
        for key in plugin.inject:
            services.setdefault(key, {'active': [], 'registered': []})
    provided = {key for key, entry in services.items() if entry['active']}
    missing = [{'plugin': plugin.id, 'service': key} for plugin in manifests if plugin.id in active
               for key in sorted(set(plugin.inject) - provided)]
    events = {event: {'mode': mode, 'listeners': [plugin.id for plugin in manifests if plugin.id in active and event in plugin.on]}
              for event, mode in host.events.items()}
    return {'schema': SCHEMA, 'host': host.package,
            'rows': [{'id': plugin.id, 'kind': plugin.kind, 'active': plugin.id in active} for plugin in manifests],
            'manifests': [plugin.document() for plugin in manifests],
            'services': services, 'missing_injects': missing, 'events': events}


def dumps(snapshot) -> str:
    """The snapshot's bytes: keys sorted, two-space indent, one trailing newline."""
    return json.dumps(snapshot, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
