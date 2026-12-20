"""Legacy import alias; notification presentation is owned by Context."""
import sys
from ..context import stmem_events as _implementation
sys.modules[__name__] = _implementation
