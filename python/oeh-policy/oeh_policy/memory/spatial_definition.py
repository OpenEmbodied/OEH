"""Service Definition `memory.spatial` (L6): what the stmem model-call helpers need from spatial memory.

Spatial memory keeps the objects the stmem perception worker measures (memory.stmem, behind memory.spatial_service). The
helpers that ask a model about those objects (perception's until F7b) ask memory for three things: the rules every model call
made for memory obeys (the stmem worker refuses a request that breaks them; the confirmation and description helpers ask
through them), the inputs memory prepares for such a call (the foreground-only object preview and the completeness wording),
and the rounding of the numbers a request carries. Before F7,
perception imported those memory modules (memory.stmem_llm_contract, memory.stmem_images, memory.stmem_completeness) and
context.input_context's rounding directly, while memory imported perception's geometry: the L3<->L6 stmem ring (W1 inventory
§5-5). This definition is the L6 half of the cut; scene.memory_evidence (oeh_policy.perception.memory_evidence_definition, L3)
is the other. The helpers reach the Provider through the host. After F7, perception's helpers still imported this definition
(an upward edge, R1.4); F7b moved them into memory, so perception imports no memory or context module at all.

This module owns the service key, the memory LLM contract, the rounding, the API a Provider exports and the registry functions.
It imports one module, the L3 definition scene.memory_evidence (which imports nothing), for MemoryLLMContractError: the stmem
worker refuses a model-call request with that class too, so it lives in the lower layer and this definition re-exports it
(R1.4, F7b). Neither definition needs a plugin host.

Since F7b the Consumers are memory's own model-call helpers (memory.stmem_confirmation, memory.stmem_semantics,
memory.stmem_semantic_client), moved out of perception: no perception module imports this definition any more. Their old
paths (oeh_policy.perception.stmem_confirmation, oeh_policy.perception.stmem_semantics and the package-root names) are
sys.modules aliases of the moved modules.

  INITIAL_PURPOSES, REJECTED_PURPOSES, MemoryLLMContractError, authorize, ask
                  the memory LLM contract, moved here unchanged from memory.stmem_llm_contract (which re-exports these very
                  objects; oeh_policy.stmem_llm_contract is that module): only declared bootstrap purposes, never a
                  memory-to-LLM review feedback loop. MemoryLLMContractError is scene.memory_evidence's class (F7b)
  rounded(value)  floats rounded to 4 places, recursively through lists and dicts: the numbers of an object confirmation
                  request. The same code as context.input_context.rounded (the context projections' rounding); a test pins
                  the two to one syntax tree until context.views (F8+) owns the projections' rounding

A Provider is the function form of docs/plugin-protocol.md R1.8: a module exporting `enabled(cfg)`, `validate_config(cfg)` and
PROVIDER_API:
  COMPLETENESS_PROMPT   the wording that asks a model for an object's visible completeness (complete, partial, occluded,
                        unknown), the categories memory records (memory.stmem_completeness)
  semantic_object_input(observation, directory, name) -> (path, kind): the image of one observation a model call is given,
                        the foreground-only preview when segmentation exists (memory.stmem_images)
A module that also exports CLASS_ENTRY (a spatial-memory class) mixes the two forms and is refused (R1.8, G5).

The registry: the rows that provide SERVICE in oeh_policy.plugins.registry, read from manifest data. One exists, ROW (row id =
service key, as memory.clock and memory.store; module memory.spatial); default(host) is its checked module. A Consumer passes
the host (oeh_policy.plugins.HOST).
"""
from ..perception.memory_evidence_definition import MemoryLLMContractError  # noqa: F401 - the L3 definition's class (F7b)

SERVICE = "memory.spatial"
ROW = SERVICE

PROVIDER_API = ("COMPLETENESS_PROMPT", "semantic_object_input")
LIFECYCLE = ("enabled", "validate_config")
CLASS_ENTRY = "SPATIAL_MEMORY"  # reserved: this definition takes the function form only


# --- the memory LLM contract (memory.stmem_llm_contract before F7, unchanged): declared bootstrap perception only; no
# memory-to-LLM review feedback loop.

INITIAL_PURPOSES=frozenset({'initial_scene_discovery','initial_scene_confirmation','first_object_confirmation','first_entity_description','number_card_reading'})
REJECTED_PURPOSES=frozenset({'visual_review','periodic_discovery','legacy_periodic_description','reidentify'})


def authorize(interaction):
    if not isinstance(interaction,dict) or not isinstance(interaction.get('request_id'),str) or not interaction['request_id'].strip():
        raise MemoryLLMContractError('memory LLM calls require a named purpose and nonempty request_id')
    purpose=interaction.get('purpose')
    if isinstance(purpose,str) and purpose in REJECTED_PURPOSES:
        raise MemoryLLMContractError('Memory-to-LLM review feedback is disabled, including explicitly requested helper calls')
    if not isinstance(purpose,str) or purpose not in INITIAL_PURPOSES:raise MemoryLLMContractError('undeclared memory LLM purpose')
    return interaction


def ask(client,purpose,request_id,text,paths,deadline,*,explicit=False,**kwargs):
    interaction=authorize({'purpose':purpose,'request_id':request_id,'explicit':explicit})
    # Test doubles preserve their original transport interface; real clients enforce at the boundary too.
    if getattr(client,'requires_interaction',False):kwargs['interaction']=interaction
    return client.ask(text,paths,deadline,**kwargs)


# --- the rounding (context.input_context.rounded, the same code)

def rounded(value):
    if isinstance(value,float):return round(value,4)
    if isinstance(value,list):return [rounded(v) for v in value]
    if isinstance(value,dict):return {k:rounded(v) for k,v in value.items()}
    return value


# --- the Provider and the registry

def check_provider(module):
    """Refuse a Provider module that lacks part of the locked API or also exports the class form (before start, not at the
    first request)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in LIFECYCLE + PROVIDER_API if not hasattr(module, key)]
    if missing:
        raise ValueError(f"{label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both a spatial-memory class ({CLASS_ENTRY}) and the function form; a spatial-memory "
                         f"module exports one form")
    return module


def registered(host) -> list:
    """The manifests of every row that provides SERVICE, in registry order. Manifest data only: nothing is imported."""
    return list(host.providers(SERVICE))


def default(host):
    """The checked Provider module of the row ROW. LookupError when the registry has no such row."""
    for row in registered(host):
        if row.id == ROW:
            return check_provider(host.module(row))
    raise LookupError(f"no {SERVICE} provider {ROW}: the registry has no row for spatial memory")
