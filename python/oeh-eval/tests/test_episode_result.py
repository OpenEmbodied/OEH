import json
from oeh_eval.episode_result import export_result


def test_summary_distinguishes_chunk_cut_execution_and_native_success(tmp_path):
    rt=tmp_path/'case'/'attempt'/'review-stmem';(rt/'teacher').mkdir(parents=True)
    events=[{'kind':'model_call','payload':{'method':'vla_inference'}},
        {'kind':'vla_full_proposal','payload':{'request_id':'vla:req','actions':[{}]*4}},
        {'kind':'policy_intent','payload':{'request_id':'req','exec_id':'execute','params':{'mode':'student','steps':2}}},
        *[{'kind':'oeh_receipt','payload':{'trace_id':f'trace:execute:{i}','native_step':i}} for i in range(2)],
        {'kind':'teacher_context_reset','payload':{}},
        {'kind':'execution_stopped','payload':{'reason':'native_terminal'}}]
    (rt/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    (rt/'teacher/call-0001-output.json').write_text(json.dumps({'usage':{'input_tokens':10,'output_tokens':2},
        'output':[],'codex':{'compaction_telemetry_enabled':True,'native_items':[{'event':'thread/compacted'}]}}))
    attempt=tmp_path/'native';attempt.mkdir();(attempt/'seal.json').write_text(json.dumps({'native_outcome':{'success':True,'score':1}}))
    r=export_result(rt,tmp_path/'result.json',attempt)
    assert r['wam']['calls']==1 and r['wam']['executed_chunks']==1 and r['wam']['short_prefix_chunks']==1
    assert r['execution']['incomplete_chunks']==0 and r['execution']['total_receipts']==2
    assert r['gpt']['context_resets']==1 and r['gpt']['provider_compactions']==1
    assert r['outcome']['success'] is True and r['gpt']['total_input_output']==12


def test_missing_native_and_old_compaction_telemetry_stay_unknown(tmp_path):
    (tmp_path/'teacher').mkdir();(tmp_path/'teacher/call-0001-output.json').write_text(json.dumps({'usage':{},'output':[]}))
    r=export_result(tmp_path,tmp_path/'result.json')
    assert r['outcome']['success'] is None and r['gpt']['provider_compactions'] is None


def test_auxiliary_only_and_invalid_action_types_do_not_block_native_result(tmp_path):
    rt=tmp_path/'runtime';(rt/'teacher').mkdir(parents=True)
    for i,action in enumerate((None, [], 'invalid'),1):
        (rt/'teacher'/f'call-{i:04d}-output.json').write_text(json.dumps({
            'usage':{'input_tokens':10,'output_tokens':2},'output':[{'type':'function_call',
                'arguments':json.dumps({'action':action,'semmem_update':{'update_id':'stored'}})}]}))
    attempt=tmp_path/'attempt';attempt.mkdir()
    (attempt/'seal.json').write_text(json.dumps({'status':'invalid_evidence',
        'native_outcome':{'valid':True,'success':True,'score':1.0}}))
    report=export_result(rt,tmp_path/'result.json',attempt)
    assert report['outcome']['success'] is True
    assert report['outcome']['archive_status']=='invalid_evidence'
    assert report['outcome']['archive_validation_determines_success'] is False
    assert report['gpt']['total_input_output']==36 and report['gpt_progress_sequence']==[]


def staged_journal(runtime, *, confirm=True):
    import hashlib
    directory=runtime/'context/interactions';directory.mkdir(parents=True)
    records=[]
    def add(kind,payload):
        raw=json.dumps(payload).encode();digest=hashlib.sha256(raw).hexdigest()
        (directory/(digest+'.json')).write_bytes(raw)
        records.append(dict(sequence=len(records),episode_id='episode',epoch=1,request_id='r',kind=kind,
            payload_ref=digest+'.json',payload_sha256=digest))
    add('reset_requested',{})
    add('reset_prepared',{})
    add('seed_submitted',{'submission_id':'s','seed_hash':'seed'})
    if confirm:
        add('reset_confirmed',{'thread_id':'new','submission':{'submission_id':'s','sequence':2,'seed_hash':'seed'}})
    add('reset_response_not_executed',{'reason':'observation advanced'})
    (directory/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    return directory,records


def test_reset_counts_confirmations_not_requests_or_discarded_actions(tmp_path):
    directory,records=staged_journal(tmp_path)
    result=export_result(tmp_path,tmp_path/'result.json')
    assert result['gpt']['context_resets']==1
    audit=result['gpt']['context_reset_audit']
    assert audit['status']=='verified_prefix' and audit['response_not_executed']==1
    assert audit['reset_requests']==audit['prepared_resets']==audit['submitted_seeds']==1
    # A final partial line cannot invent a second reset; expose prefix coverage.
    with (directory/'index.jsonl').open('a') as f:f.write('{"kind":"reset_confirmed"')
    audit=export_result(tmp_path,tmp_path/'result.json')['gpt']['context_reset_audit']
    assert audit['confirmed_resets']==1 and not audit['journal_complete_line']


def test_unconfirmed_reset_is_zero_but_corrupt_or_missing_staged_journal_is_unknown(tmp_path):
    directory,records=staged_journal(tmp_path,confirm=False)
    assert export_result(tmp_path,tmp_path/'result.json')['gpt']['context_resets']==0
    (directory/records[2]['payload_ref']).write_text('{}')
    result=export_result(tmp_path,tmp_path/'result.json')
    assert result['gpt']['context_resets'] is None
    assert result['gpt']['context_reset_audit']['status']=='verification_failed'
    (directory/'index.jsonl').unlink()
    (tmp_path/'configuration.json').write_text(json.dumps({'review':{'teacher':{
        'context_policy':{'policy':'reset-policy','input_limit':120000}}}}))
    missing=export_result(tmp_path,tmp_path/'result.json')['gpt']
    assert missing['context_resets'] is None and missing['context_reset_audit']['status']=='journal_missing'


def test_missing_configuration_does_not_prove_zero_resets(tmp_path):
    assert export_result(tmp_path,tmp_path/'result.json')['gpt']['context_resets'] is None
    (tmp_path/'configuration.json').write_text('[]')
    assert export_result(tmp_path,tmp_path/'result.json')['gpt']['context_reset_audit']['status']=='mode_unknown'
    (tmp_path/'configuration.json').write_text(json.dumps({'review':{'teacher':{'context_policy':'base-policy'}}}))
    assert export_result(tmp_path,tmp_path/'result.json')['gpt']['context_resets']==0


def test_duplicate_confirmation_cannot_inflate_reset_count(tmp_path):
    directory,records=staged_journal(tmp_path)
    duplicate={**records[3],'sequence':len(records)}
    with (directory/'index.jsonl').open('a') as f:f.write(json.dumps(duplicate)+'\n')
    result=export_result(tmp_path,tmp_path/'result.json')
    assert result['gpt']['context_resets'] is None
    assert result['gpt']['context_reset_audit']['status']=='verification_failed'


def test_hash_valid_nonobject_reset_payload_is_unknown_not_export_failure(tmp_path):
    import hashlib
    directory,records=staged_journal(tmp_path)
    raw=b'[]'
    (directory/records[3]['payload_ref']).write_bytes(raw)
    records[3]['payload_sha256']=hashlib.sha256(raw).hexdigest()
    (directory/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    result=export_result(tmp_path,tmp_path/'result.json')
    assert result['gpt']['context_resets'] is None
    assert result['gpt']['context_reset_audit']['reason']=='reset payload is not an object'


def test_planner_replacements_use_candidate_ids_and_edit_consumes_proposal(tmp_path):
    history=tmp_path/'memory';history.mkdir()
    history.joinpath('action-history.jsonl').write_text(''.join(json.dumps({
        'stage':'candidate','request_id':'r','evidence':{'candidate_id':identity,'valid_actions':[{}]*4}})+'\n'
        for identity in ('old','selected')))
    events=[{'kind':'planner_wam_query','payload':{'request_id':'r','result':{'status':'proposed','candidate_id':identity}}}
            for identity in ('old','selected')]
    events += [{'kind':'policy_intent','payload':{'request_id':'r','exec_id':'e','params':{
        'candidate_id':'selected','mode':'edit','steps':2}}},
        *[{'kind':'oeh_receipt','payload':{'trace_id':f't:e:{i}','native_step':i}} for i in range(2)]]
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    report=export_result(tmp_path,tmp_path/'result.json')
    assert report['wam']['completed_proposals']==2 and report['wam']['unused_proposals']==1
    assert report['action_sequence'][0]['candidate_steps']==4
    assert report['execution']['steps_by_mode']['edit']==2


def test_missing_planner_horizon_stays_unknown_without_erasing_query(tmp_path):
    (tmp_path/'events.jsonl').write_text(json.dumps({'kind':'planner_wam_query','payload':{
        'request_id':'r','result':{'status':'proposed','candidate_id':'c'}}})+'\n')
    report=export_result(tmp_path,tmp_path/'result.json')
    assert report['wam']['completed_proposals']==1
    assert report['wam']['candidate_audit']['unknown_candidate_horizons']==1


def test_native_expiry_counter_is_separate_from_invalid_input(tmp_path):
    (tmp_path/'events.jsonl').write_text(json.dumps({'kind':'planner_candidate_expired',
        'payload':{'request_id':'r','error':'native observation advanced'}})+'\n')
    report=export_result(tmp_path,tmp_path/'result.json')
    assert report['gpt']['stale_candidate_responses']==1
    assert report['gpt']['invalid_decisions']==0
    (tmp_path/'events.jsonl').write_text('')
    assert export_result(tmp_path,tmp_path/'result.json')['gpt']['stale_candidate_responses'] is None
    (tmp_path/'events.jsonl').write_text(json.dumps({'kind':'teacher_summary',
        'payload':{'stale_candidate_responses':0}})+'\n')
    assert export_result(tmp_path,tmp_path/'result.json')['gpt']['stale_candidate_responses']==0


def legacy_fast_events(identity='fast-1', count=3):
    return [
        {'kind':'policy_intent','payload':{'exec_id':identity,'brain':'fast',
            'params':{'mode':'vla','execute_steps':count,'observation_id':'obs'}}},
        {'kind':'model_call','payload':{'method':'vla_inference','request_id':'vla:'+identity}},
        {'kind':'vla_full_proposal','payload':{'actions':[{}]*count}},
        *[{'kind':'oeh_receipt','payload':{'trace_id':f't:{identity}:{i}','native_step':i}} for i in range(count)],
    ]


def test_real_legacy_fast_schema_exports_without_inventing_teacher_identity(tmp_path):
    events=legacy_fast_events()+legacy_fast_events('fast-2',2)
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    (tmp_path/'configuration.json').write_text(json.dumps({'mode':'fast'}))
    report=export_result(tmp_path,tmp_path/'result.json')
    assert report['gpt']['completed_calls']==0 and report['gpt']['total_input_output']==0
    assert report['wam']['calls']==report['wam']['completed_proposals']==report['wam']['executed_chunks']==2
    assert report['wam']['executed_steps']==5 and report['wam']['unused_proposals']==0
    assert report['execution']['steps_by_mode']=={'vla':5}
    assert all(s['request_id'] is None for s in report['action_sequence'])
    assert [s['exec_id'] for s in report['action_sequence']]==['fast-1','fast-2']
    assert [s['candidate_steps'] for s in report['action_sequence']]==[3,2]
    assert report['action_sequence'][0]['acknowledged_command_rows']==3


def test_legacy_proposal_without_matching_generation_stays_unattributed(tmp_path):
    events=[e for e in legacy_fast_events() if e['kind']!='model_call']
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    report=export_result(tmp_path,tmp_path/'result.json')
    assert report['wam']['completed_proposals']==0
    assert report['wam']['candidate_audit']['unattributed_legacy_proposals']==1
    assert report['action_sequence'][0]['candidate_steps'] is None


def test_overlapping_unidentified_generations_are_not_joined_by_return_order(tmp_path):
    a,b=legacy_fast_events('a'),legacy_fast_events('b')
    events=a[:2]+b[:2]+a[2:]+b[2:]
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    report=export_result(tmp_path,tmp_path/'result.json')
    assert report['wam']['completed_proposals']==0
    assert report['wam']['candidate_audit']['legacy_generation_ambiguity_detected']
    assert report['wam']['candidate_audit']['unattributed_legacy_proposals']==2
    assert report['execution']['total_receipts']==6


def test_legacy_non_wam_primitive_keeps_its_mode_and_not_a_fake_wam_call(tmp_path):
    events=legacy_fast_events()
    events=[e for e in events if e['kind'] not in ['model_call','vla_full_proposal']]
    events[0]['payload']['brain']='slow';events[0]['payload']['params']['mode']='eef'
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    report=export_result(tmp_path,tmp_path/'result.json')
    assert report['wam']['calls']==report['wam']['executed_chunks']==0
    assert report['execution']['steps_by_mode']=={'eef':3}
    assert report['action_sequence'][0]['request_id'] is None
