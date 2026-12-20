"""Read an atomic monitor snapshot. No model calls, log scans or network by default.

    python -m oeh_eval.progress
    python -m oeh_eval.progress --snapshot /path/to/monitor/latest.json --json
"""
import argparse
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo
from datetime import datetime


def compact(data, now=None, stale_after=30):
    age=max(0,(time.time() if now is None else now)-data['epoch'])
    rows=[]
    for r in data['setups']:
        b=r.get('llm_budget') or {};native=r.get('native_outcome') or {};usage=r.get('model_usage') or {}
        rows.append({'setup':r['setup'],'status':r['status'],'step':r.get('native_step'),
            'limit':r.get('step_limit'),'tokens':usage.get('input_output_total',b.get('reported_input_output')),'token_limit':usage.get('token_limit',b.get('limit')),
            'budget_blocked':b.get('blocked',False),'success':native.get('success'),'score':native.get('score'),
            'reason':str(r.get('status_reason') or b.get('reason') or '')[:240],'evidence_ready':r.get('evidence_ready',False),
            'warnings':([str(r['policy_fatal'])[:240]] if r.get('policy_fatal') else [])+r.get('infrastructure_markers',[])+(['no_activity_300s'] if r.get('activity_warning') else []),
            'query_errors':sum(v for k,v in r.get('query_statuses',{}).items() if k not in ['ok','resolved','ambiguous','not_observed'])})
    terminal=bool(data.get('formal_finished')) and all(r['status'] not in ['queued','starting','running'] for r in rows)
    return {'updated_utc':data['updated_utc'],'age_s':round(age,1),'stale':age>stale_after and not terminal,'setups':rows,'queue_exit':data.get('formal_finished')}


def add_parser(sub):
    parser=sub.add_parser('progress',help='compact cached experiment progress; no LLM calls')
    from oeh_eval.artifacts import results_root
    parser.add_argument('--snapshot',type=Path,default=results_root()/'raw/progress-latest.json')
    parser.add_argument('--json',action='store_true',help='bounded machine-readable status, no raw logs')
    parser.add_argument('--watch',type=float,default=0,metavar='SECONDS')
    parser.add_argument('--changes-only',action='store_true',help='with --watch, emit only status/result/error transitions')
    parser.add_argument('--stale-after',type=float,default=30)
    return parser


def run(args):
    if args.watch<0 or args.stale_after<0:raise ValueError('interval and stale-after must be nonnegative')
    previous=None
    while True:
        try:data=compact(json.loads(args.snapshot.read_text(encoding="utf-8")),stale_after=args.stale_after)
        except (OSError,ValueError,KeyError) as e:
            print(json.dumps({'status':'snapshot_unavailable','error_type':type(e).__name__,'path':str(args.snapshot)}));return 2
        key=json.dumps([{k:v for k,v in row.items() if k not in ['step','tokens','limit','token_limit']} for row in data['setups']],sort_keys=True)+str(data['stale'])
        if not args.changes_only or key!=previous:
            if args.json:print(json.dumps(data,separators=(',',':')),flush=True)
            else:
                stamp=datetime.fromtimestamp(time.time()-data['age_s'],ZoneInfo('Asia/Shanghai')).strftime('%m-%d %H:%M:%S')
                print(f"{stamp} Shanghai | age={data['age_s']}s"+(' STALE' if data['stale'] else ''),flush=True)
                for r in data['setups']:
                    step=f"{r['step']}/{r['limit']}" if r['step'] is not None else '-'
                    tok=f"{r['tokens']:,}/{r['token_limit']:,}" if r['tokens'] is not None else '-'
                    outcome=f" success={r['success']} score={r['score']}" if r['success'] is not None else ''
                    alerts=f" warnings={r['warnings']}" if r['warnings'] else ''
                    print(f"{r['setup']}: {r['status']} step={step} tokens={tok} query_errors={r['query_errors']}"+outcome+alerts,flush=True)
            previous=key
        if not args.watch or data['queue_exit']:return 1 if data['stale'] else 0
        time.sleep(max(.1,args.watch))


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command');p=add_parser(sub)
    import sys
    args=parser.parse_args(['progress',*sys.argv[1:]])
    try:return run(args)
    except KeyboardInterrupt:return 130

if __name__=='__main__':raise SystemExit(main())
