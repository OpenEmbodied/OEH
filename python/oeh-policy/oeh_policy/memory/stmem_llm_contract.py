"""Declared bootstrap perception only; no memory-to-LLM review feedback loop.

The contract lives in the Service Definition memory.spatial (oeh_policy.memory.spatial_definition) since F7; this module
re-exports the very objects under its old path (oeh_policy.stmem_llm_contract is this module)."""
from .spatial_definition import INITIAL_PURPOSES, REJECTED_PURPOSES, MemoryLLMContractError, ask, authorize  # noqa: F401
