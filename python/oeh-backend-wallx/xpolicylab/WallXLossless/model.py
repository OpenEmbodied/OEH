"""Server side: XPolicyLab policy/WallX's Model, every request's memory frames decoded back to raw arrays first."""
from XPolicyLab.policy.WallX.model import Model as WallXModel

from .lossless import Decoder


class Model(WallXModel):
    def __init__(self, model_cfg):
        super().__init__(model_cfg)
        self._frames = Decoder()

    def infer(self, obs):
        return super().infer(self._frames.decode(obs))

    def infer_batch(self, obs_list):
        return super().infer_batch([self._frames.decode(obs) for obs in obs_list])
