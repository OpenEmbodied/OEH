"""New own logins are admitted only as append-only fallbacks at account refusal."""
import sys

import pytest

from oeh_policy.codex_teacher import CodexClient, CodexConversation, read_accounts
from oeh_policy.teacher import TeacherFatal, TeacherUnavailable
from test_codex_teacher import fake, FAKE, teacher_cfg, first_body, requests


def setup(tmp_path, homes=('/acct/a',)):
    listing = tmp_path / 'accounts.txt'
    listing.write_text('\n'.join(homes) + '\n')
    cfg = teacher_cfg(codex_accounts_file=str(listing), max_attempts=1)
    client = CodexClient(cfg, workdir=tmp_path, prompt='frozen prompt', argv_prefix=[sys.executable, str(FAKE)])
    return listing, client, first_body(CodexConversation(cfg, 'episode', 'frozen prompt'))


def test_appended_login_is_used_at_refusal_and_same_thread_resumes(fake, tmp_path):
    state, plan = fake;plan({'error': 'usageLimitExceeded'}, {'mode': 'student', 'steps': 2})
    listing, client, body = setup(tmp_path)
    listing.write_text('/acct/a\n/acct/b\n')
    try:
        data, errors = client.create(body)
        assert client.account == 1 and client.accounts == ['/acct/a', '/acct/b']
        assert data['codex']['account_registry_events'][0]['status'] == 'accounts_appended'
        assert errors[0]['code'] == 'usageLimitExceeded'
        assert [r['method'] for r in requests(state)].count('thread/start') == 1
        assert [r['method'] for r in requests(state)].count('thread/resume') == 1
    finally:
        client.close()


def test_append_does_not_switch_or_reload_a_successful_active_login(fake, tmp_path):
    listing, client, body = setup(tmp_path)
    listing.write_text('/acct/a\n/acct/b\n')
    try:
        data, _ = client.create(body)
        assert data['codex']['account'] == 0
        assert client.accounts == ['/acct/a'] and client.account_registry_events == []
    finally:
        client.close()


@pytest.mark.parametrize('replacement', ['/acct/b\n/acct/a\n', '/acct/replacement\n', 'relative/path\n', ''])
def test_reorder_replace_or_invalid_registry_never_redirects_the_episode(fake, tmp_path, replacement):
    _, plan = fake;plan({'error': 'unauthorized'})
    listing, client, body = setup(tmp_path)
    listing.write_text(replacement)
    try:
        with pytest.raises(TeacherFatal):
            client.create(body)
        assert client.accounts == ['/acct/a'] and client.account == 0
        assert client.account_registry_events[-1]['status'] in {'non_append_change_ignored', 'registry_unavailable_or_invalid'}
    finally:
        client.close()


def test_invalid_edit_still_preserves_an_already_approved_backup(fake, tmp_path):
    _, plan = fake;plan({'error': 'usageLimitExceeded'}, {'mode': 'student', 'steps': 1})
    listing, client, body = setup(tmp_path, homes=('/acct/a', '/acct/b'))
    listing.write_text('/acct/unapproved-replacement\n')
    try:
        data, _ = client.create(body)
        assert data['codex']['account'] == 1 and client.accounts == ['/acct/a', '/acct/b']
    finally:
        client.close()


def test_provider_capacity_is_not_a_reason_to_rotate_accounts_or_replay(fake, tmp_path):
    state, plan = fake;plan({'error': 'serverOverloaded'})
    listing, client, body = setup(tmp_path)
    listing.write_text('/acct/a\n/acct/b\n')
    try:
        with pytest.raises(TeacherUnavailable):
            client.create(body)
        assert client.account == 0 and len(client.accounts) == 1 and not client.account_registry_events
        assert [r['method'] for r in requests(state)].count('turn/start') == 1
    finally:
        client.close()


def test_explicit_constructor_accounts_remain_frozen(fake, tmp_path):
    _, plan = fake;plan({'error': 'usageLimitExceeded'})
    listing, unused, body = setup(tmp_path)
    unused.close()
    cfg = teacher_cfg(codex_accounts_file=str(listing), max_attempts=1)
    client = CodexClient(cfg, workdir=tmp_path, prompt='frozen prompt', accounts=['/acct/a'], argv_prefix=[sys.executable, str(FAKE)])
    listing.write_text('/acct/a\n/acct/b\n')
    try:
        with pytest.raises(TeacherFatal):
            client.create(body)
        assert client.accounts == ['/acct/a'] and not client.account_registry_events
    finally:
        client.close()


def test_duplicate_registry_entries_are_rejected(tmp_path):
    listing = tmp_path / 'accounts.txt';listing.write_text('/acct/a\n/acct/a\n')
    with pytest.raises(ValueError, match='duplicate'):
        read_accounts(str(listing))


def test_invalid_registry_entry_is_not_copied_into_errors(tmp_path):
    listing = tmp_path / 'accounts.txt';listing.write_text('PRIVATE_VALUE_NOT_A_DIRECTORY\n')
    with pytest.raises(ValueError) as caught:
        read_accounts(str(listing))
    assert 'PRIVATE_VALUE' not in str(caught.value)


def test_live_append_cannot_add_unreserved_attempts_to_standalone_input_budget(fake, tmp_path):
    state, plan = fake;plan({'error': 'usageLimitExceeded'})
    listing, client, body = setup(tmp_path)
    client.cfg['input_context'] = {'enforce_budget': True}
    listing.write_text('/acct/a\n/acct/b\n')
    try:
        with pytest.raises(TeacherFatal) as caught:
            client.create(body)
        assert client.accounts == ['/acct/a'] and client.account == 0
        assert caught.value.errors[-1]['account_registry_status'] == 'append_deferred_uncovered_input_budget'
        assert [r['method'] for r in requests(state)].count('turn/start') == 1
    finally:
        client.close()
