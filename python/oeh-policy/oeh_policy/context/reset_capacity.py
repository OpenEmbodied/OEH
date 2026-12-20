"""Explicit input capacity for staged reset; estimates never replace billed usage."""
import math


def validate_policy(policy, teacher):
    if 'candidate_retirement' in policy:
        raise ValueError('context_policy.candidate_retirement was removed; omit it. Whole-episode candidate replay is not supported.')
    allowed = {'policy', 'input_limit', 'soft_ratio', 'reserve_tokens', 'tokenizer_multiplier',
               'provider_reserve', 'context_window', 'output_reserve', 'enforce_budget'}
    if set(policy) - allowed or policy.get('policy') != 'reset-policy':
        raise ValueError('invalid staged context_policy')
    cfg = {'soft_ratio': .75, 'reserve_tokens': 2000, 'tokenizer_multiplier': 1.15,
           'provider_reserve': 7500, 'enforce_budget': True, **policy}
    if type(cfg['enforce_budget']) is not bool:
        raise ValueError('context_policy.enforce_budget must be boolean')
    for key in ('input_limit', 'reserve_tokens', 'provider_reserve'):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(f'context_policy.{key} must be a positive integer')
    for key, low, high in (('soft_ratio', 0, 1), ('tokenizer_multiplier', 1, 3)):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'invalid context_policy.{key}')
        if not (low < value < high if key == 'soft_ratio' else low <= value <= high):
            raise ValueError(f'invalid context_policy.{key}')
    hard = cfg['input_limit']
    if 'context_window' in cfg or 'output_reserve' in cfg:
        if any(type(cfg.get(k)) is not int or cfg[k] <= 0 for k in ('context_window', 'output_reserve')):
            raise ValueError('context_window/output_reserve must be paired positive integers')
        hard = min(hard, cfg['context_window'] - cfg['output_reserve'])
    bounded = teacher.get('input_context') or {}
    if bounded and bounded.get('enforce_budget', True):
        hard = min(hard, bounded.get('main_call_input_limit', 15000))
    if not 0 < cfg['reserve_tokens'] < hard:
        raise ValueError('reset reserve must be smaller than effective input limit')
    cfg.update(strategy='stage-reset-v1', hard_limit=hard,
               soft_limit=min(math.floor(hard * cfg['soft_ratio']), hard - cfg['reserve_tokens']))
    if cfg['soft_limit'] < 1:
        raise ValueError('reset soft threshold is empty')
    return cfg


def exceeds_capacity(controller, capacity):
    """Local hard refusal only; the numeric limit remains a soft-threshold reference."""
    return (controller.settings.get('enforce_budget', True)
            and capacity['estimated_input'] + capacity['reserve_tokens'] > controller.settings['hard_limit'])


def estimate(controller, brain, items, *, seed=False):
    # items are the full visible epoch, including pending exactly once. Codex
    # output records become attributed text, not live function calls.
    visible = [item if item.get('type') in ('text', 'image') else
               {'type': 'text', 'text': item.get('arguments', str(item))} for item in items]
    body = controller.materialize({'input': visible})
    # The estimate is the service context.estimate (the default estimate, asked of the registry), with the stage reset's own
    # settings: it reads tokenizer_multiplier and provider_reserve only. Imported here, as llm_budget does, for the host.
    from oeh_policy import plugins
    from . import estimate_service
    result = estimate_service.default(plugins.HOST).input_estimate(body, brain.prompt, brain.tool, controller.settings)
    result.update(hard_limit=controller.settings['hard_limit'], soft_limit=controller.settings['soft_limit'],
                  hard_limit_enforced=controller.settings.get('enforce_budget', True),
                  reserve_tokens=controller.settings['reserve_tokens'] if seed else 0,
                  source='complete_visible_epoch_proxy', epoch=controller.generation)
    return result
