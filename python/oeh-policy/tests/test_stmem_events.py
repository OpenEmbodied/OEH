import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from oeh_policy.stmem_events import SpatialEvents,validate_working_set
from oeh_policy.stmem import SpatialMemory
from oeh_policy.stmem_queries import query_memory
from test_stmem_confirmation import obs,response


def confirmed(tmp_path):
    m=SpatialMemory(tmp_path/'memory',require_confirmation=True)
    m.update([obs(tmp_path)],0);key=next(iter(m.identity.pending))
    m.identity.confirm(key,response(key),{'kind':'fixture'},.05)
    eid=m.update([obs(tmp_path,.1)],.1)[0]
    return m,eid


def test_notifications_only_send_changed_current_entities_and_never_replay_working_set(tmp_path):
    m,eid=confirmed(tmp_path);stream=SpatialEvents();ws={'phase':'inspect','entity_ids':[],'reason':'Initial view'}
    first=stream.notify(m.context(.1),ws,'frame0')
    assert set(first)=={'entities'} and first['entities'][0]['entity_id']==eid
    same=stream.notify(m.context(.1),ws,'frame1');assert same is None
    assert stream.notify(m.context(.1),ws,'frame1') is None
    ws={'phase':'read','entity_ids':[eid],'reason':'Read this card'}
    selected=stream.notify(m.context(.1),ws,'frame1');assert selected is None
    m.mark_field_deleted(eid,'box.R',reason='uncertain',now=.2)
    updated=stream.notify(m.context(.2),ws,'frame2')
    assert updated['entities'][0]['box']['R']=='deleted'
    assert stream.states[eid]['box']['R']=='deleted'
    assert m.entities[eid]['state']['box']['R']!='deleted' # Immutable numerical evidence remains.
    assert query_memory(m,'current',entity_id=eid)['box']['R']=='deleted'
    m.restore_field(eid,'box.R',reason='new valid evidence',now=.3)
    assert m.query('current',eid)['box']['R']!='deleted'
    assert m.query('at',eid,start=.25)['last_observed_state']['box']['R']=='deleted'
    assert m.query('at',eid,start=.1)['last_observed_state']['box']['R']!='deleted'
    with pytest.raises(ValueError):validate_working_set({'phase':'x','entity_ids':['unknown'],'reason':''},m.context(.3))


def test_tentative_owns_existing_unobserved_entity_and_merges_only_on_full_return(tmp_path):
    m,eid=confirmed(tmp_path);partial=obs(tmp_path,.2,completeness='partial');partial['bbox_2d']=[20,20,35,50]
    assert m.update([partial],.2)==[eid]
    assert len(m.entities)==1 and m.query('current',eid)['visibility']=='occluded'
    assert m.identity.has_tentative(eid) and m.entities[eid]['history'][-1]['time']==.1
    assert m.update([obs(tmp_path,.3)],.3)==[eid]
    assert not m.identity.has_tentative(eid) and m.query('current',eid)['visibility']=='visible'
    tracks=m.entities[eid]['tracking_observations'];assert len(tracks)==1 and tracks[0]['status']=='deleted'
    assert query_memory(m,'trajectory',entity_id=eid)['tracking_observations'][0]['time']==.2
    assert (m.directory/'entities'/eid/'tentative'/tracks[0]['observation_id']/'metadata.json').is_file()
    assert tracks[0]['bbox_2d']==[20,20,35,50]


def test_partial_without_owner_or_with_full_owner_this_frame_is_invalid(tmp_path):
    m=SpatialMemory(tmp_path/'empty',require_confirmation=True)
    assert m.update([obs(tmp_path,completeness='partial')],0)==[None]
    assert m.entities=={} and m.identity.pending=={} and m.identity.tentative=={}
    m,eid=confirmed(tmp_path)
    full=obs(tmp_path,.2);part=obs(tmp_path,.2,completeness='partial');part['bbox_2d']=[20,20,30,50]
    assert m.update([full,part],.2)==[eid,None]
    assert m.query('current',eid)['visibility']=='visible' and not m.identity.has_tentative(eid)


def test_snapshot_has_all_entities_and_last_complete_frame_not_latest_partial(tmp_path):
    m,eid=confirmed(tmp_path)
    partial=obs(tmp_path,.2,completeness='partial');partial['bbox_2d']=[20,20,40,50]
    m.update([partial],.2)
    result=query_memory(m,'snapshot',now=.2,include_images=True,image_kind='last_complete_bbox',max_images=32)
    assert result['next_offset'] is None and len(result['entities'])==1
    assert result['entities'][0]['visibility']=='occluded'
    assert result['images']==[] # Scene views are supplied by the runtime, object crops only by explicit query.
    crop=query_memory(m,'current',entity_id=eid,now=.2,include_images=True,image_kind='last_complete_bbox')
    assert crop['images'][0]['observed_time']==.1
    assert max(crop['images'][0]['size'])<=32


def test_full_snapshot_paginates_without_losing_entities_or_using_incomplete_image(tmp_path):
    m,eid=confirmed(tmp_path)
    second=obs(tmp_path,.2,x=200);m.update([second],.2)
    key=next(k for k,p in m.identity.pending.items() if p['status']=='proposed')
    m.identity.confirm(key,response(key),{},.25)
    other=m.update([obs(tmp_path,.3),obs(tmp_path,.3,x=200)],.3)[1]
    assert other and other!=eid
    page1=query_memory(m,'snapshot',now=.3,include_images=True,limit=1,max_images=32)
    page2=query_memory(m,'snapshot',now=.3,include_images=True,limit=1,offset=page1['next_offset'],max_images=32)
    assert page2['next_offset'] is None and {page1['entities'][0]['entity_id'],page2['entities'][0]['entity_id']}=={eid,other}
    assert '_image_items' not in page1 and '_image_items' not in page2
    # No complete crop must remain an explicit missing image, never a partial fallback.
    archive=m.directory/'entities'/other/'trajectory.jsonl'
    rows=[json.loads(line) for line in archive.read_text().splitlines()]
    for row in rows:
        if row.get('observation'):row['observation']['completeness']='partial'
    archive.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    missing=query_memory(m,'current',entity_id=other,include_images=True,image_kind='last_complete_bbox')
    assert '_image_items' not in missing and missing['image_status']=='no_complete_image_at_or_before_time'


@pytest.mark.asyncio
async def test_teacher_persists_model_working_set_and_sends_events_in_persistent_input(tmp_path):
    from oeh_policy.teacher import TeacherBrain
    from oeh_policy.codex_teacher import CodexConversation
    from oeh_policy.stmem_runtime import tool
    from oeh_policy.review import tool_spec
    m,eid=confirmed(tmp_path)
    ws={'phase':'read','entity_ids':[eid],'reason':'Read the card'}
    m.set_working_set(ws,.1,'f1')
    assert query_memory(m,'snapshot',now=.1)['working_set']['entity_ids']==[eid]
    brain=TeacherBrain.__new__(TeacherBrain)
    brain.runtime=SimpleNamespace(output=tmp_path,cfg={"stmem": {"enabled": True}},episode_id="episode",closed=False,
        stmem=SimpleNamespace(last_context=m.context(.1)),method=SimpleNamespace(limits={'student_max_steps':4}),emit=lambda *args:None)
    brain.cfg={'model':'fixture','reasoning_effort':'low','api':'codex_app_server'}
    brain.prompt='fixture';brain.tool=tool(tool_spec());brain.calls=brain.failed_calls=0
    brain.tokens={'input':0,'cached_input':0,'output':0,'reasoning':0};brain.cost=0
    brain.directory=tmp_path/'teacher';brain.directory.mkdir()
    brain.conversation=CodexConversation(brain.cfg,'episode',brain.prompt,brain.tool)
    brain.context_controller.spatial_events=SpatialEvents();brain.working_set=ws
    sent=[]
    class Client:
        def create(self,body):
            sent.append(copy.deepcopy(body))
            return {'output':[{'type':'function_call','call_id':'c','arguments':'{}'}],'usage':{'input_tokens':100,'output_tokens':1}},[]
    brain.client=Client();packet={'request_id':'r','observation_id':'f1','sim_time_s':.1,'spatial_context':m.context(.1)}
    from oeh_policy.memory.episode_memory import EpisodeMemory
    brain.runtime.memory = EpisodeMemory(tmp_path / 'episode-memory')
    brain.runtime.stmem.read_scene_frame = AsyncMock(return_value={'status': 'not_observed', 'snapshot': None})
    brain.runtime.memory.observe(packet, {})
    brain.runtime.stmem.read_snapshot = AsyncMock(return_value={'status': 'ok', 'snapshot': m.context(.1)})
    brain.conversation.add_packet('current frame',[])
    await brain._call(packet)
    first=json.loads(sent[0]['input'][-2]['text'])['stmem_notification']
    assert set(first)=={'entities'} and first['entities'][0]['entity_id']==eid
    packet['observation_id']='f2'
    brain.runtime.memory.observe(packet, {})
    brain.conversation.add_packet('next frame, same objects',[])
    await brain._call(packet)
    assert [item['text'] for item in sent[1]['input'] if item.get('type')=='text'][0]=='next frame, same objects'
    assert 'state_context' in json.loads(sent[1]['input'][-1]['text'])
    m.mark_field_deleted(eid,'description',reason='invalidated',now=.2)
    brain.runtime.stmem.last_context={'entities': []}  # Query cache cannot override committed state.
    brain.runtime.stmem.read_snapshot.return_value = {'status': 'ok', 'snapshot': m.context(.2)}
    packet['sim_time_s'] = .2
    # A different measurement time is a new decision, not an annotation of the
    # old request's pinned spatial snapshot.
    packet['request_id'] = 'r2'
    packet['observation_id'] = 'f3'
    brain.runtime.memory.observe(packet, {})
    brain.conversation.add_error('query result')
    await brain._call(packet)
    delta=json.loads(sent[2]['input'][-2]['text'])['stmem_notification']
    assert delta['entities'][0]['description']=='deleted'
    assert len(brain.conversation.items)>len(sent[1]['input']) # History was retained, not rebuilt.
    assert not any('Spatial entity snapshot for this decision' in str(b) for b in sent)
    brain.memory_replies=[({'memory_update_response':{'status':'stored'}},[])]
    await brain._call(packet)
    assert len(sent)==4 and brain.memory_replies==[]
    assert json.loads(sent[-1]['input'][-2]['text'])['memory_update_response']['status']=='stored'
    await brain._call(packet)
    assert len(sent)==5 and not any('memory_update_response' in str(item) for item in sent[-1]['input'])



def test_frame_time_worker_and_tracking_metadata_do_not_resend_unchanged_entities(tmp_path):
    m,eid=confirmed(tmp_path);stream=SpatialEvents();snapshot=m.context(.1)
    first=stream.notify(snapshot,{'phase':'read','entity_ids':[eid]},'f0')
    entity=first['entities'][0]
    assert set(entity['box'])=={'center','R','dimensions'}
    assert not {'working_set','events','snapshot_time','initial_review_status','sequence','meaning'} & set(first)
    assert not {'tracking_revision','field_status','geometry_provenance','history'} & set(entity)
    later=copy.deepcopy(snapshot);later.update(snapshot_time=100,status='stale_worker_unavailable',initial_review_status='reviewed')
    later['entities'][0].update(time=100,age_s=100,tracking_revision=999)
    later['entities'][0]['box'].update(points=9000,fit='another_fit')
    assert stream.notify(later,{'phase':'another phase','entity_ids':[eid]},'f100') is None
    # Only the changed entity's CURRENT state is sent; no previous state or frame records.
    later['entities'][0]['label']='corrected card'
    changed=stream.notify(later,{},'f101')
    assert len(changed['entities'])==1 and changed['entities'][0]['label']=='corrected card'
    assert changed['entities'][0]['observed_at']==100
    assert 'history' not in str(changed) and 'frame100' not in str(changed)
    assert stream.notify({'entities':[]},{},'f102') is None


def test_missing_field_tombstone_is_sent_once_and_never_reuses_prior_value():
    e={'entity_id':'entity_fixture','label':'card','description':'white card',
       'box':{'center':[0,0,1],'R':[[1,0,0],[0,1,0],[0,0,1]],'dimensions':[.1,.2,.01]}}
    stream=SpatialEvents();stream.notify({'entities':[e]},{},'f0')
    del e['box']['R'];del e['description']
    changed=stream.notify({'entities':[e]},{},'f1')['entities'][0]
    assert changed['box']['R']==changed['description']=='deleted'
    assert stream.notify({'entities':[e]},{},'f2') is None


def test_moving_partial_updates_anchor_with_unknown_pose_and_notifies(tmp_path):
    m,eid=confirmed(tmp_path)
    stream=SpatialEvents();stream.notify(m.context(.1))
    original=copy.deepcopy(m.entities[eid]['state'])
    for i,x in enumerate([35,55,75,95],2):
        part=obs(tmp_path,i/10,completeness='partial');part['bbox_2d']=[x,20,x+30,50]
        assert m.update([part],i/10)==[eid]
        current=m.query('current',eid,now=i/10)
        assert current['bbox_2d']==part['bbox_2d']
        assert current['box']['center'] is None and current['box']['R'] is None
        assert current['last_complete']['time']==.1
        assert current['box']['dimensions']==original['box']['dimensions']
        assert current['tracking_support']['observation_ids']
        assert current['lifecycle']=='active'
        notification=stream.notify(m.context(i/10))
        assert notification['entities'][0]['bbox_2d']==part['bbox_2d']
        assert notification['entities'][0]['box']['R'] is None
    assert m.entities[eid]['state']=={**original,'visibility':'occluded'}
    assert m.query('current',eid,now=1.)['box']['center'] is None


def test_stale_geometry_is_unknown_and_partial_history_remains_queryable(tmp_path):
    m,eid=confirmed(tmp_path)
    m.update([], .2,visibility={eid:'occluded'})
    stale=m.query('current',eid,now=.2)
    assert stale['box']['R'] is None and stale['box']['center'] is None
    assert stale['current']['box']['R'] is None
    assert stale['last_complete']['time']==.1
    part=obs(tmp_path,.3,completeness='partial');part['bbox_2d']=[30,20,60,50]
    m.update([part],.3)
    assert m.query('at',eid,start=.3)['last_tracking_state']['box']['R'] is None
    assert query_memory(m,'trajectory',entity_id=eid)['tracking_states'][0]['time']==.3
    m.mark_field_deleted(eid,'box.dimensions',reason='invalid template',now=.3)
    assert m.query('current',eid)['current']['box']['dimensions']=='deleted'


def test_trajectory_pagination_does_not_hide_longer_partial_stream(tmp_path):
    m,eid=confirmed(tmp_path)
    for i in range(2,7):
        part=obs(tmp_path,i/10,completeness='partial');part['bbox_2d']=[25,20,55,50]
        m.update([part],i/10)
    page=query_memory(m,'trajectory',entity_id=eid,limit=2)
    assert page['total_states']==1 and page['total_tracking_states']==5 and page['next_offset']==2
    page2=query_memory(m,'trajectory',entity_id=eid,offset=2,limit=2)
    assert not page2['states'] and len(page2['tracking_states'])==2 and page2['next_offset']==4
