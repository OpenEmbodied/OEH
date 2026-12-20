"""Test stub of `libero.libero`: benchmark paths from `$LIBERO_CONFIG_PATH/config.yaml`.

`single_eval.py` writes that file (`_write_libero_config`) before it imports LIBERO.
"""

import os

import yaml


def get_libero_path(query_key):
    with open(os.path.join(os.environ["LIBERO_CONFIG_PATH"], "config.yaml")) as handle:
        config = yaml.safe_load(handle)
    return config[query_key]
