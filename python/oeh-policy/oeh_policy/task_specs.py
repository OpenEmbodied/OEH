"""Public task descriptions only; no task-native observation, counter or reducer."""

PRESS_TASK_SPEC = {"id":"press_by_number-public-v1", "source_pin":"ee67a1468510da7624a089164402359f2afc72c8",
    "protocol":"red0 full press/release cycles n0 times -> blue full cycle -> red1 full cycles n1 times -> blue full cycle -> both arms home",
    "global_counts":"Exactly n0/n1/2 respective press edges; excess cannot be repaired by more presses",
    "role_assumption":"Naive red0/red1 left-to-right; cards above the red buttons. Verify visually, never read layout metadata.",
    "release_note":"Full visible spring return before another press; a touch or commanded downstroke is not proof."}


def prepare_public_task_protocol(config, task):
    """Prepare an explicitly selected task; never infer rules from scoring state.

    Campaign builders call this after setting the task name. Runtime continues
    to require the explicit protocol switch; historical configs are unchanged.
    """
    if config['review'].get('task') != task:
        raise ValueError('task name must be bound before public protocol preparation')
    protocol = PRESS_TASK_SPEC['id'] if task == 'press_by_number' else None
    for section in ('review', 'stmem'):
        if section not in config:
            continue
        if protocol:
            config[section]['task_protocol'] = protocol
        else:
            config[section].pop('task_protocol', None)
    return protocol


def validate_prepared_task_protocol(config, task):
    """Fail preparation when an expected public protocol was lost or misbound."""
    expected = PRESS_TASK_SPEC['id'] if task == 'press_by_number' else None
    if config['review'].get('task') != task:
        raise ValueError('prepared task identity mismatch')
    for section in ('review', 'stmem'):
        if section in config and config[section].get('task_protocol') != expected:
            raise ValueError(f'{task}: {section}.task_protocol must be {expected!r}')
    return expected
