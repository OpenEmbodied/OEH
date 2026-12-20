"""Context-owned compatibility normalization; base never initiates history resets."""
import copy


def reset_settings(teacher):
    policy = teacher.get('context_policy', 'base-policy')
    staged = isinstance(policy, dict)
    if staged and 'reset_policy' in teacher:
        raise ValueError('object context_policy cannot accompany legacy reset_policy')
    if not staged and (not isinstance(policy, str) or policy not in {'base-policy', 'reset-policy'}):
        raise ValueError('unknown context_policy')
    settings = teacher.get('reset_policy', {})
    if not staged and policy == 'base-policy':
        if settings:
            raise ValueError('reset_policy requires context_policy=reset-policy')
        return None
    if teacher.get('api') != 'codex_app_server':
        raise ValueError('reset-policy currently requires codex_app_server')
    if teacher.get('channel', 'python') != 'python':
        raise ValueError('reset-policy requires the Python teacher channel')
    # Retries replay only a provider-failed turn after thread/revert drops it; unknown delivery is never retried
    # (codex_teacher.exact_replay_required).
    if type(teacher.get('max_attempts', 4)) is not int or teacher.get('max_attempts', 4) < 1:
        raise ValueError('reset-policy requires an integer max_attempts >= 1')
    if staged:
        from .reset_capacity import validate_policy
        return validate_policy(policy, teacher)
    if not isinstance(settings, dict) or set(settings) - {'input_tokens', 'min_calls', 'max_resets'}:
        raise ValueError('invalid reset_policy settings')
    result = {'input_tokens': None, 'min_calls': 8, 'max_resets': 1, **settings}
    for key, value in result.items():
        if key == 'input_tokens' and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f'reset_policy.{key} must be a positive integer')
    result['strategy'] = 'full-replay-v1'
    return result


def base_teacher_settings(teacher):
    result = copy.deepcopy(teacher)
    reset_settings(result)
    # Retain support for historical configs without letting their reset interval
    # enable a context strategy that base does not implement.
    result["context_reset_every"] = 0
    return result


def stmem_settings(runtime):
    """Context-only legacy STMem query/projection controls, detached per reader."""
    from oeh_policy.configuration import stmem_configuration
    return stmem_configuration(runtime).for_owner("context")
