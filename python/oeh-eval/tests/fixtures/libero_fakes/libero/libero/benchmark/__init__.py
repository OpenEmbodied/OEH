"""Test stub of `libero.libero.benchmark`: suites in `libero_task_map` order (task order 0).

Init states are read from `<init_states>/<suite>/<task>.pruned_init` (JSON here,
torch-pickled upstream). The fixture writes the task map next to this file.
"""

import json
import os
from typing import NamedTuple

from libero.libero import get_libero_path
from libero.libero.benchmark.libero_suite_task_map import libero_task_map


class Task(NamedTuple):
    name: str
    language: str
    problem: str
    problem_folder: str
    bddl_file: str
    init_states_file: str


BENCHMARK_MAPPING = {}


def register_benchmark(target_class):
    BENCHMARK_MAPPING[target_class.__name__.lower()] = target_class
    return target_class


def get_benchmark_dict(help=False):
    return BENCHMARK_MAPPING


def get_benchmark(benchmark_name):
    return BENCHMARK_MAPPING[benchmark_name.lower()]


class Benchmark:
    name = ""

    def __init__(self, task_order_index=0):
        if task_order_index != 0:
            raise ValueError("fixture models task order 0 only")
        self.tasks = [Task(task, " ".join(task.split("_")), "Libero", self.name, f"{task}.bddl",
                           f"{task}.pruned_init") for task in libero_task_map[self.name]]
        self.n_tasks = len(self.tasks)

    def get_num_tasks(self):
        return self.n_tasks

    def get_task(self, i):
        return self.tasks[i]

    def get_task_init_states(self, i):
        path = os.path.join(get_libero_path("init_states"), self.tasks[i].problem_folder,
                            self.tasks[i].init_states_file)
        with open(path) as handle:
            return json.load(handle)


for _suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
    register_benchmark(type(_suite.upper(), (Benchmark,), {"name": _suite}))
