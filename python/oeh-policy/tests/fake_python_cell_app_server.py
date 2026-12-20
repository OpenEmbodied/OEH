"""Noauth stdio peer extension: an actual delivered cell before typed failure.

Reuses the existing recorded-shape reconstruction peer. No Native/provider,
credentials, model inference or extra action authority is implemented here.
"""
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('controlled_peer',Path(__file__).with_name('fake_reconstruction_app_server.py'))
peer=importlib.util.module_from_spec(spec);spec.loader.exec_module(peer)
original_packet,original_next=peer.packet_of,peer.next_turn
semantic={}


def packet_of(items):
    global semantic
    for item in items:
        if item.get('type')=='text' and item.get('text','').startswith('{'):
            value=json.loads(item['text'])
            if 'semantic_context' in value:semantic=value['semantic_context']
    return original_packet(items)


def next_turn():
    plan=original_next()
    if 'python_cell' not in plan:return plan
    return {'text':json.dumps(dict(action={'kind':'python_cell','cell_id':'stdio-origin-cell',
        'code':plan['python_cell'],'row_budget':4},memory_update=None,memory_query=[],
        stmem_working_set=None,after_action=[],task_binding={'node_id':'current','revision':semantic['revision']+1},
        semmem_update={'update_id':'stdio-cell-prepare','expected_revision':semantic['revision'],
            'operations':[{'operation':'prepare','node_id':'current',
                'achievement_condition':'Controlled public numeric EEF transport only.',
                'required_evidence':['public observations']}]}))}


peer.packet_of,peer.next_turn=packet_of,next_turn
if __name__=='__main__':peer.main()
