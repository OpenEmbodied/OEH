"""Compatibility entry for oeh_policy.perception.stmem_perception; one implementation."""
import sys as _sys
from .perception import stmem_perception as _implementation
if __name__ == "__main__":
    _implementation.main()
else:
    _sys.modules[__name__] = _implementation
