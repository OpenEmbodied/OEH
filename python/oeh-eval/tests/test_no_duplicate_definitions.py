"""No scope in the evaluator, the policy runtime or the SDK defines the same name twice.

eval/stable is built by merging parallel work lines. Two lines that each add a method with the same name merge
without a textual conflict, and Python keeps only the last definition: the rdmem line's
RoboDojoScenario.additional_evidence (layout selection) was silently replaced by the L13 review's one (runtime
seal) until the layout tests caught it. This check fails such a merge by name, before any behaviour test has to.
"""

import ast
import collections
from pathlib import Path
import tempfile
import unittest

PYTHON = Path(__file__).resolve().parents[2]
PACKAGES = [PYTHON / "oeh-eval/oeh_eval", PYTHON / "oeh-policy/oeh_policy", PYTHON / "oeh-sdk/oeh_sdk"]
DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def repeated_definitions(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for scope in [tree, *(node for node in ast.walk(tree) if isinstance(node, DEFINITIONS))]:
        counts = collections.Counter()
        for node in scope.body:
            if not isinstance(node, DEFINITIONS):
                continue
            decorators = [ast.unparse(d) for d in getattr(node, "decorator_list", [])]
            if any(d.endswith((".setter", ".deleter")) or "overload" in d for d in decorators):
                continue                      # property accessors and typing overloads repeat a name on purpose
            counts[node.name] += 1
        owner = getattr(scope, "name", "<module>")
        shown = path.relative_to(PYTHON) if path.is_relative_to(PYTHON) else path
        found += [f"{shown}: {owner}.{name} defined {n} times" for name, n in counts.items() if n > 1]
    return found


class NoDuplicateDefinitionsTest(unittest.TestCase):
    def test_every_package_scope_defines_each_name_once(self):
        sources = [path for package in PACKAGES if package.is_dir() for path in sorted(package.rglob("*.py"))]
        self.assertTrue(sources, "no package sources found")
        problems = [problem for path in sources for problem in repeated_definitions(path)]
        self.assertEqual(problems, [])

    def test_the_check_sees_a_shadowed_method(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "shadowed.py"
            path.write_text("class A:\n    def f(self):\n        return 1\n\n    def f(self):\n        return 2\n",
                            encoding="utf-8")
            self.assertEqual(len(repeated_definitions(path)), 1)


if __name__ == "__main__":
    unittest.main()
