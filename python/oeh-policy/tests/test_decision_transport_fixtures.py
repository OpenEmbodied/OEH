"""The shared decision.transport fixture, Python's side (docs/plugin-protocol.md R13.4; A4b).

crates/oeh-proto/fixtures/decision_transport/brain_channel.json lists review.teacher.api values with the transport whose
capabilities each reads (null: the definition's UNKNOWN) and whether the brain channel admits it. The Rust tests read the
same file: oeh-proto's transport table (compiled in from crates/oeh-proto/generated/decision-transports.json with
include_str!) and oeh-brain's brain-teacher row, which admits a transport by its brain_channel instead of a hand-written
name. Here the same cases go through the Service Definition (transport_service.capabilities) and validate_review, so both
sides answer one fixture from one definition.
"""
import json
from pathlib import Path

import pytest

from oeh_policy import plugins
from oeh_policy.contracts import validate_review
from oeh_policy.decision import transport_service

ROOT = Path(__file__).parents[3]
FIXTURE = 'crates/oeh-proto/fixtures/decision_transport/brain_channel.json'
TABLE = 'crates/oeh-proto/generated/decision-transports.json'
CASES = json.loads((ROOT / FIXTURE).read_text(encoding='utf-8'))['cases']


def expected(case):
    """The capabilities the fixture says the case's api reads."""
    if case['transport'] is None:
        return transport_service.UNKNOWN
    return transport_service.provider(plugins.HOST, case['transport']).CAPABILITIES


def teacher_block(case, channel):
    """A review.teacher block for the case's api that validate_review accepts on the python channel when the api is a
    transport: the credential, base_url and prices its capabilities ask for."""
    capabilities = expected(case)
    block = {'api': case['api'], 'model': 'synthetic-teacher', 'reasoning_effort': 'high', 'channel': channel,
             capabilities['credential'] or 'api_key_file': '/creds/teacher.txt'}
    if capabilities['requires_base_url']:
        block['base_url'] = 'http://127.0.0.1:9/v1'
    if capabilities['billed_per_token']:
        block['prices_usd_per_million'] = {'input': 1, 'cached_input': 0.1, 'output': 8}
    return block


def case_id(case):
    return json.dumps(case['api'])


def test_the_fixture_lists_every_transport_in_the_tables_order():
    """A transport added to the table is added to the fixture (the Rust tests check the same)."""
    table = json.loads((ROOT / TABLE).read_text(encoding='utf-8'))
    names = [entry['name'] for entry in table['transports']]
    assert [case['transport'] for case in CASES if case['transport'] is not None] == names
    assert names == list(transport_service.names(plugins.HOST))
    assert len({json.dumps(case['api']) for case in CASES}) == len(CASES)


@pytest.mark.parametrize('case', CASES, ids=case_id)
def test_each_api_reads_the_capabilities_the_fixture_names(case):
    assert transport_service.capabilities(plugins.HOST, case['api']) == expected(case)
    assert expected(case)['brain_channel'] is case['brain_channel']


@pytest.mark.parametrize('case', CASES, ids=case_id)
def test_validate_review_admits_on_the_brain_channel_what_the_fixture_says(case):
    """The block is valid on the python channel whenever the api is a transport, so a brain-channel refusal is the
    channel's, not the block's; an api that is no transport is refused on both channels."""
    if case['transport'] is None:
        for channel in ('python', 'brain'):
            with pytest.raises(ValueError, match='review.teacher.api must be one of'):
                validate_review({'teacher': teacher_block(case, channel)})
        return
    assert validate_review({'teacher': teacher_block(case, 'python')})['teacher']['api'] == case['api']
    if case['brain_channel']:
        assert validate_review({'teacher': teacher_block(case, 'brain')})['teacher']['channel'] == 'brain'
    else:
        with pytest.raises(ValueError, match=f'review.teacher.channel brain runs only the .* not {case["api"]}$'):
            validate_review({'teacher': teacher_block(case, 'brain')})
