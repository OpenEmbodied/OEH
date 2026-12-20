"""Test stub of the torch calls in LIBERO-Plus single_eval.py `_control_seed` (no RNG of its own)."""


def manual_seed(seed):
    return seed


class _Cuda:
    @staticmethod
    def manual_seed_all(seed):
        return seed


class _Cudnn:
    deterministic = False


class _Backends:
    cudnn = _Cudnn()


cuda = _Cuda()
backends = _Backends()
