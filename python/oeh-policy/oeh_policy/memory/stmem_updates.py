"""Primary-model annotations are claims tied to saved evidence, never geometry measurements."""
import copy
import hashlib
import json


def update_schema():
    nullable = lambda n: {"type":["string","null"],"maxLength":n}
    return {"type":"object","additionalProperties":False,
        "properties":{"update_id":{"type":"string","minLength":1,"maxLength":120},
            "annotations":{"type":"array","maxItems":32,"items":{"type":"object","additionalProperties":False,
                "properties":{"entity_id":{"type":"string"},"observation_id":{"type":"string"},
                    "label":nullable(180),"description":nullable(800),
                    "completeness":{"type":["string","null"],"enum":["complete","partial","occluded",None]}},
                "required":["entity_id","observation_id","label","description","completeness"]}}},
        "required":["update_id","annotations"]}


def validate_update(value):
    if not isinstance(value,dict) or set(value)!={"update_id","annotations"}:
        raise ValueError("memory_update requires update_id and annotations")
    if not isinstance(value["update_id"],str) or not 1<=len(value["update_id"])<=120:
        raise ValueError("invalid update_id")
    annotations=value["annotations"]
    if not isinstance(annotations,list) or len(annotations)>32:raise ValueError("invalid annotations")
    for item in annotations:
        if not isinstance(item,dict) or set(item)!={"entity_id","observation_id","label","description","completeness"}:
            raise ValueError("invalid annotation fields")
        if any(not isinstance(item[k],str) or not item[k] for k in ("entity_id","observation_id")):
            raise ValueError("annotation requires entity and evidence IDs")
        for key,limit in (("label",180),("description",800)):
            if item[key] is not None and (not isinstance(item[key],str) or not item[key].strip() or len(item[key])>limit):
                raise ValueError("invalid annotation "+key)
        if item["completeness"] not in (None,"complete","partial","occluded"):
            raise ValueError("invalid completeness")


# Only these fields belong to an annotation. Rollback never rewrites geometry,
# tracking, identity, or historical observations. Disk writes remain non-atomic.
_ANNOTATION_FIELDS = ("context_label", "semantic_label", "description_record",
    "description_status", "semantic_annotation", "semantic_annotation_history")


def apply_update(memory, value, now, call_id):
    validate_update(value)
    previous = {eid: {key: copy.deepcopy(entity[key]) for key in _ANNOTATION_FIELDS if key in entity}
                for eid in {item["entity_id"] for item in value["annotations"]}
                if (entity := memory.entities.get(eid)) is not None}
    try:
        return _apply_update(memory, value, now, call_id)
    except Exception:
        # A failed persistence step must not leak partial live semantics into a
        # later unrelated successful snapshot. Do not claim disk rollback.
        for eid, fields in previous.items():
            entity = memory.entities[eid]
            for key in _ANNOTATION_FIELDS:
                if key in fields:
                    entity[key] = fields[key]
                else:
                    entity.pop(key, None)
        raise


def _apply_update(memory, value, now, call_id):
    validate_update(value)
    digest=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    cache=getattr(memory,"primary_updates",{})
    previous=cache.get(value["update_id"])
    if previous:
        if previous[0]!=digest:raise ValueError("update_id reused with different content")
        return copy.deepcopy(previous[1])
    items=[]
    for annotation in value["annotations"]:
        eid=annotation["entity_id"]; entity=memory.entities.get(eid)
        if entity is None:
            items.append({"entity_id":eid,"status":"unknown_entity"});continue
        evidence=[]
        # Only evidence actually archived under this identity can be referenced.
        for pattern in entity.get("patterns",[]):
            if pattern.get("observation_id")==annotation["observation_id"]:evidence.append(pattern)
        for observation in entity.get("tracking_observations",[])+entity.get("tracking_history",[])+memory.identity.tentative.get(eid,[]):
            if (observation.get("observation_id") or observation.get("evidence"))==annotation["observation_id"]:evidence.append(observation)
        state=entity.get("tracking_current") or entity["state"]
        if state.get("evidence")==annotation["observation_id"]:evidence.append(state)
        if not evidence:
            items.append({"entity_id":eid,"status":"unknown_evidence"});continue
        source={"kind":"primary_llm_annotation","call_id":call_id,"update_id":value["update_id"],
            "observation_id":annotation["observation_id"],"observed_at":evidence[0].get("time"),"known_at":now}
        if annotation["label"] is not None:
            entity.pop("context_label",None)
            entity["semantic_label"]=annotation["label"]
        if annotation["description"] is not None:
            entity["description_record"]={"text":annotation["description"],"source":source,
                "observation_id":annotation["observation_id"],"time":now}
            entity["description_status"]="primary_annotated"
        record={**copy.deepcopy(annotation),"source":source,"verified":False}
        entity["semantic_annotation"]=record
        entity.setdefault("semantic_annotation_history",[]).append(record)
        memory.log("primary_memory_update",record)
        memory.archive_summary(entity)
        items.append({"entity_id":eid,"status":"stored","verified":False})
    result={"update_id":value["update_id"],"items":items}
    cache[value["update_id"]]=(digest,copy.deepcopy(result));memory.primary_updates=cache
    return result
