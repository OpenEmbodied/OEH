"""Current task-policy Memory routing and model reply formatting.

Memory returns domain results; Context owns reply envelopes, image projection,
size bounds and next-call delivery. No helper model is constructed here.
"""
import json

from oeh_policy.memory.facade import MemoryFacade
from oeh_policy.memory.task_tree_runtime import source
from .operation_records import record, run_aux
from .config import stmem_settings


def memory_access(runtime):
    api = getattr(runtime, "memory_api", None)
    if api is not None:
        return api
    return MemoryFacade(episode=getattr(runtime, "memory", None),
                        spatial=getattr(runtime, "stmem", None),
                        semantic=getattr(runtime, "task_tree", None))


def task_update(brain, envelope, packet, call_id):
    """A dependent action must not run after an invalid TaskTree mutation."""
    value = envelope.get("semmem_update")
    if value is None:
        return
    tree = getattr(brain.runtime, "task_tree", None)
    replies = getattr(brain, "memory_replies", [])
    record(brain, packet, call_id, 'semmem_update', 'started', inputs=value, update_id=value.get('update_id') if isinstance(value, dict) else None)
    try:
        if tree is None:
            raise ValueError("task-tree policy is not enabled")
        result = memory_access(brain.runtime).update_semantic(value,
            source=source(packet, call_id, brain.runtime, getattr(brain, "semmem_evidence", None)))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        record(brain, packet, call_id, 'semmem_update', 'exception', error_type=type(exc).__name__)
        replies.append(({"semmem_update_response": {"status": "update_failed", "error": str(exc)}}, []))
        brain.memory_replies = replies
        raise ValueError("TaskTree update failed; dependent action not executed: " + str(exc)) from exc
    replies.append(({"semmem_update_response": result}, []))
    record(brain, packet, call_id, 'semmem_update', 'returned', result=result)
    brain.memory_replies = replies
    brain.runtime.emit("semmem_update", {"call_id": call_id, "revision": tree.revision,
                                         "update_id": value["update_id"]})


async def adjuncts(brain, envelope, packet, call_id):
    """Local pre-action operations; replies enter the next model context, not another helper call."""
    replies=getattr(brain,"memory_replies",[])
    memory=memory_access(brain.runtime)
    update=envelope.get("memory_update")
    queries=envelope.get("memory_query",[])
    if not isinstance(queries,list) or len(queries)>stmem_settings(brain.runtime).get("max_query_calls",4):
        replies.append(({"memory_query_response":{"status":"invalid_query_batch"}},[]));queries=[]
    if update is not None:
        try:result=await run_aux(brain, packet, call_id, 'memory_update', memory.update_spatial,
                                 update,now=packet["sim_time_s"],call_id=call_id)
        except (ValueError,TypeError,KeyError,RuntimeError,OSError,TimeoutError) as exc:
            from ..teacher import TeacherFatal
            if isinstance(exc, TeacherFatal):
                raise
            result={"status":"update_failed","error":str(exc)[:300]}
        brain.runtime.emit("primary_memory_update",{"call_id":call_id,"result":result})
        replies.append(({"memory_update_response":result},[]))
    for query in queries:
        try:
            if not isinstance(query,dict) or set(query)!={"query_id","query"} or not isinstance(query["query_id"],str):
                raise ValueError("query requires query_id and query")
            is_task = isinstance(query["query"], dict) and query["query"].get("kind") == "task_tree_query"
            if is_task:
                result = await run_aux(brain, packet, call_id, 'memory_query', memory.query, "semmem", query["query"])
            else:
                result=await run_aux(brain, packet, call_id, 'memory_query', memory.query, "stmem", query["query"],now=packet["sim_time_s"])
            images=result.pop("_image_items",[])
            result.pop("spatial_context",None)
            if not is_task and len(json.dumps(result))>24000:
                result={"status":"result_too_large","hint":"paginate with a smaller limit"};images=[]
        except (ValueError,TypeError,KeyError,RuntimeError,OSError,TimeoutError) as exc:
            from ..teacher import TeacherFatal
            if isinstance(exc, TeacherFatal):
                raise
            result={"status":"query_failed","error":str(exc)[:300]};images=[]
        brain.runtime.emit("primary_memory_query",{"call_id":call_id,"query":query,"result":result})
        replies.append(({"memory_query_response":{"query_id":query.get("query_id") if isinstance(query,dict) else None,
            "result":result}},images))
    brain.memory_replies=replies
