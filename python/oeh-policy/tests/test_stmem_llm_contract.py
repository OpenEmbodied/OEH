import time
from types import SimpleNamespace
import numpy as np
import pytest
from oeh_policy.stmem_llm_contract import authorize,MemoryLLMContractError
from oeh_policy.stmem_perception import PerceptionWorker
from oeh_policy.memory.stmem_semantic_client import SemanticClient  # moved out of stmem_perception (F7b)
from test_stmem_events import confirmed
from test_stmem_confirmation import obs


def test_anonymous_and_undeclared_calls_are_rejected_before_transport():
    client=SemanticClient.__new__(SemanticClient)
    with pytest.raises(MemoryLLMContractError):client.ask('free prompt',[],time.monotonic()+10)
    with pytest.raises(MemoryLLMContractError):authorize({'purpose':'invented','request_id':'x'})
    with pytest.raises(MemoryLLMContractError):authorize({'purpose':'visual_review','request_id':'x'})
    with pytest.raises(MemoryLLMContractError):authorize({'purpose':'visual_review','request_id':'x','explicit':True})


def test_legacy_observation_loop_never_discovers_or_describes_periodically(tmp_path):
    class Semantic:
        cfg={'model':'fixture'};statuses=[]
        def ask(self,*args,**kwargs):raise AssertionError('unsolicited helper call')
    class Models:
        def infer(self,rgb,k,labels):return rgb,np.ones(rgb.shape[:2]),k,[]
    source=tmp_path/'rgb.npz';np.savez(source,rgb=np.zeros((10,10,3),np.uint8),K=np.eye(3),world_from_camera=np.eye(4))
    worker=PerceptionWorker({'identity_mode':'legacy','labels':['block'],'description_mode':'legacy_periodic'},tmp_path/'worker',Models(),Semantic())
    for i in range(12):worker.process({'input':str(source),'time':i/10,'camera':'cam_head','frame_id':'world'})
    worker.close()


def test_real_boundary_records_purpose_and_rejects_duplicate_request(tmp_path):
    import json
    from PIL import Image
    from test_stmem_artifacts_semantic import fake_semantic
    client=fake_semantic(tmp_path);path=tmp_path/'bbox.png';Image.new('RGB',(16,16)).save(path)
    interaction={'purpose':'first_entity_description','request_id':'one-object'}
    client.ask('describe',[path],time.monotonic()+20,interaction=interaction)
    row=json.loads((tmp_path/'calls.jsonl').read_text())
    assert row['interaction']==interaction
    with pytest.raises(MemoryLLMContractError):client.ask('describe',[path],time.monotonic()+20,interaction=interaction)
    assert len((tmp_path/'calls.jsonl').read_text().splitlines())==1


def test_explicit_helper_request_is_not_a_primary_llm_correction(tmp_path):
    class Models:pass
    worker=PerceptionWorker({'identity_mode':'legacy','labels':['block']},tmp_path/'worker',Models())
    assert not hasattr(worker,'visual_reviews')
    with pytest.raises(MemoryLLMContractError,match='primary LLM corrections'):
        worker.process({'llm_request':{'purpose':'visual_review','request_id':'not-allowed'}})
    worker.close()
