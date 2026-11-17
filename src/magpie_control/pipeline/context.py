"""The pickup's shared context: the notebook namespace, and the code that sets it up.

Rollout step 9 moves notebook cell 8 (the pickup, ~1,700 lines sharing ~520 names)
into one module per stage. As a first pass the shared state is not untangled: the
"PickupContext" is the notebook's globals dict itself. Each stage keeps the cell's
code verbatim in a function `_stage()` that is run with that dict as its global
namespace (run_in_namespace), so every read, every write (declared `global` at the
top of the stage), every `'X' in globals()` check, every nested function and every
background thread behaves exactly as when the code was a notebook cell. Tight
per-stage inputs and outputs come in a later pass, as the Restructure Plan says.
"""
import builtins
import types


def run_in_namespace(stage_function, namespace):
    """Call stage_function with `namespace` (a dict, normally the notebook's globals()) as its globals.

    stage_function must take no arguments and have no closure. Functions it defines
    inherit the same globals, so helpers and background threads created by one stage
    keep seeing the live notebook namespace in later stages, exactly as before.
    """
    if "__builtins__" not in namespace:
        namespace["__builtins__"] = builtins
    bound_stage = types.FunctionType(stage_function.__code__, namespace, stage_function.__name__)
    return bound_stage()
