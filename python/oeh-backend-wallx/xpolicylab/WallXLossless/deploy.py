"""Client side: XPolicyLab policy/WallX's official episode loop, unchanged, with infer requests encoded losslessly."""
from XPolicyLab.policy.WallX import deploy as wallx

from .lossless import Encoder, call


class _Lossless:
    def __init__(self, client):
        self._client = client
        self._encoder = Encoder()

    def call(self, func_name=None, obs=None, **kwargs):
        if func_name in ("infer", "infer_batch") and not kwargs:
            return call(self._client, self._encoder, func_name, obs)
        return self._client.call(func_name=func_name, obs=obs, **kwargs)

    def __getattr__(self, name):
        return getattr(self._client, name)


def eval_one_episode(TASK_ENV, model_client):
    return wallx.eval_one_episode(TASK_ENV, _Lossless(model_client))


def eval_one_episode_batch(TASK_ENV, model_client):
    return wallx.eval_one_episode_batch(TASK_ENV, _Lossless(model_client))
