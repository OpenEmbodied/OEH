import argparse
import json
from oeh_eval.progress import compact,run


def test_compact_reports_native_outcome_and_freshness_without_raw_logs():
    source={'epoch':100.,'updated_utc':'2026-10-17T17:00:00Z','setups':[
        {'setup':'review-stmem','status':'completed','native_step':452,'step_limit':700,'native_outcome':{'success':True,'score':1.},'llm_budget':{'reported_input_output':3338933,'limit':5000000},'events':{'sensitive_long_history':'never output'}},
        {'setup':'review','status':'queued'}]}
    out=compact(source,now=105.)
    assert not out['stale'] and out['setups'][0]['success'] and out['setups'][0]['tokens']==3338933
    assert 'events' not in out['setups'][0] and out['setups'][1]['tokens'] is None
    assert compact(source,now=200.)['stale']


def test_stale_or_missing_snapshot_cannot_report_current_success(tmp_path,capsys):
    path=tmp_path/'status.json'
    args=argparse.Namespace(snapshot=path,json=True,watch=0,changes_only=False,stale_after=30)
    assert run(args)==2 and 'snapshot_unavailable' in capsys.readouterr().out
    path.write_text(json.dumps({'epoch':0,'updated_utc':'1970-01-01T00:00:00Z','setups':[]}))
    assert run(args)==1 and json.loads(capsys.readouterr().out)['stale']


def test_terminal_snapshot_stays_valid_after_monitor_stops():
    d={'epoch':0,'updated_utc':'1970-01-01T00:00:00Z','formal_finished':{'status':'cancelled_by_user'},'setups':[{'setup':'review','status':'aborted_by_user'}]}
    assert not compact(d,now=10000)['stale']


def test_unlimited_usage_is_visible_without_a_budget_ledger():
    d={'epoch':100.,'updated_utc':'now','setups':[{'setup':'press','status':'running',
       'model_usage':{'input_output_total':12000000,'cached_input_tokens':10000000,'token_limit':None}}]}
    row=compact(d,now=105.)['setups'][0]
    assert row['tokens']==12000000 and row['token_limit'] is None and not row['budget_blocked']
