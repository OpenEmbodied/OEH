"""Content-addressed public definitions; tree revisions remain snapshot/binding versions."""
import copy
import hashlib
import json

from .interaction_records import encoded

DYNAMIC = {'queue_position', 'is_current'}


def expand(value, definitions):
    """Resolve old-thread references before selecting a new independent seed."""
    if isinstance(value, list):
        return [expand(v, definitions) for v in value]
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    if 'semantic_node_ref' in value and set(value) <= {'semantic_node_ref', 'view'}:
        result = copy.deepcopy(definitions[value['semantic_node_ref']]['node'])
        result.update(copy.deepcopy(value.get('view', {})))
        return result
    return {k: expand(v, definitions) for k, v in value.items()
            if k != 'semantic_node_definitions'}


def node_text(conversation, text):
    try:
        source = json.loads(text)
    except (ValueError, TypeError):
        return text
    if not isinstance(source, dict):
        return text
    known = getattr(conversation, '_context_semantic_definitions', {})
    views = getattr(conversation, '_context_semantic_views', {})
    groups = {}

    def revision_for(value, inherited):
        if str(value.get('schema', '')).startswith('oeh.semmem.'):
            revision = value.get('revision')
            return revision if type(revision) is int and revision >= 0 else None
        return inherited

    def node(value, revision):
        return (revision is not None and isinstance(value.get('node_id'), str)
                and value.get('kind') in {'subgoal', 'event'})

    def collect(value, revision=None, partial=False):
        if isinstance(value, list):
            for item in value:
                collect(item, revision, partial)
        elif isinstance(value, dict):
            revision = revision_for(value, revision)
            if node(value, revision):
                key = (value['node_id'], revision)
                definition = {k: copy.deepcopy(v) for k, v in value.items() if k not in DYNAMIC}
                groups.setdefault(key, []).append((definition, partial))
            else:
                for field, item in value.items():
                    collect(item, revision, field in {"current_task", "partial_tree"})
    collect(source)
    # Compatible partial/full occurrences share the most complete public definition.
    canonical = {}
    for key, variants in groups.items():
        full = [value for value, partial in variants if not partial]
        if full and any(value != full[0] for value in full[1:]):
            continue  # Full public views disagree: preserve separate content versions.
        merged = {}
        for variant, _ in variants:
            if all(k not in merged or merged[k] == v for k, v in variant.items()):
                merged.update(variant)
            else:
                merged = None
                break
        if merged is not None:
            canonical[key] = merged
    added = {}

    def visit(value, revision=None, partial=False):
        if isinstance(value, list):
            return [visit(v, revision, partial) for v in value]
        if not isinstance(value, dict):
            return value
        revision = revision_for(value, revision)
        if node(value, revision):
            key = (value['node_id'], revision)
            definition = canonical.get(key, {k: copy.deepcopy(v) for k, v in value.items() if k not in DYNAMIC})
            # Reuse a prior fuller definition only when every supplied field agrees.
            exact = [ident for ident, row in known.items()
                     if row['node_id'] == key[0]
                     and row['node'] == definition]
            compatible = [ident for ident, row in known.items()
                          if row['node_id'] == key[0] and ident in views.get(key, ())
                          and all(k in row['node'] and row['node'][k] == v
                                  for k, v in definition.items())]
            # A partial view cannot adjudicate conflicting full definitions.
            ident = exact[0] if exact else compatible[0] if partial and len(compatible) == 1 else None
            if ident is None:
                row = {'node_id': key[0], 'node': definition}
                ident = 'node-' + hashlib.sha256(encoded(row)).hexdigest()[:24]
                if ident not in known:
                    known[ident] = copy.deepcopy(row)
                    added[ident] = copy.deepcopy(row)
            # Partial omissions may borrow only a fuller view witnessed at THIS
            # revision; never import an older status/completion into a new snapshot.
            views.setdefault(key, set()).add(ident)
            result = {'semantic_node_ref': ident}
            dynamic = {k: copy.deepcopy(v) for k, v in value.items() if k in DYNAMIC}
            if dynamic:
                result['view'] = dynamic
            return result
        return {k: visit(v, revision, k in {"current_task", "partial_tree"}) for k, v in value.items()}
    projected = visit(source)
    if added:
        projected['semantic_node_definitions'] = added
    conversation._context_semantic_definitions = known
    conversation._context_semantic_views = views
    return json.dumps(projected, separators=(',', ':'), ensure_ascii=False)
