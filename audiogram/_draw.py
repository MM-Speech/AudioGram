"""Run one restricted spectrogram drawing, then validate the numeric grid."""

import ast
import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NUMPY_NAMES = set(
    """
array asarray zeros ones full zeros_like ones_like full_like arange linspace
exp exp2 log log1p log10 sqrt sin cos tanh abs power floor ceil round clip
minimum maximum where interp sum mean max min stack concatenate outer
transpose reshape broadcast_to repeat tile sign argmax argmin diff gradient convolve
hanning float32 float64 int32 int64 pi newaxis array_split empty
isfinite isinf isnan nan_to_num pad mod fmod remainder nonzero flatnonzero
searchsorted signbit log2 hypot ceil floor linspace triu tril meshgrid quantile
logical_and logical_or logical_not logical_xor minimum maximum prod cumsum
indices eye zeros_like ones_like full_like repeat roll flip flipud fliplr
int8 int16 uint8 bool_ dot sinc rint add bincount any all empty_like ndim ix_ square size errstate
""".split()
)
ARRAY_MEMBERS = set(
    """
shape ndim size T astype reshape ravel flatten copy transpose sum mean max
min clip squeeze repeat argmax argmin append extend insert get keys items values fill dot at index split reduce sort float64 any all
""".split()
)
NUMPY_ALIASES = {"hann": np.hanning}
BUILTINS = (
    "abs",
    "all",
    "any",
    "bool",
    "callable",
    "dict",
    "enumerate",
    "float",
    "int",
    "isinstance",
    "len",
    "list",
    "max",
    "min",
    "pow",
    "range",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
)
FORBIDDEN = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Delete,
)


def audit(source):
    tree = ast.parse(source)
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "draw"]
    if len(entries) != 1:
        raise ValueError("Expected one top-level draw()")
    args = entries[0].args
    if args.args or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg:
        raise ValueError("draw() takes no arguments")

    # Normalize equivalent expressions without exposing private Python attributes.
    class Normalize(ast.NodeTransformer):
        def visit_Import(self, node):
            if len(node.names) == 1 and node.names[0].name == "numpy" and node.names[0].asname == "np":
                return ast.copy_location(ast.Pass(), node)
            return node

        def visit_IfExp(self, node):
            if isinstance(node.test, ast.Constant) and node.test.value is False:
                return self.visit(node.orelse)
            return self.generic_visit(node)

        def visit_Call(self, node):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "__len__"
                and not node.args
                and not node.keywords
            ):
                call = ast.Call(
                    func=ast.Name(id="len", ctx=ast.Load()), args=[node.func.value], keywords=[]
                )
                return ast.copy_location(self.generic_visit(call), node)
            return self.generic_visit(node)

    tree = ast.fix_missing_locations(Normalize().visit(tree))
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                expr = item.context_expr
                if not (
                    isinstance(expr, ast.Call)
                    and isinstance(expr.func, ast.Attribute)
                    and isinstance(expr.func.value, ast.Name)
                    and expr.func.value.id == "np"
                    and expr.func.attr == "errstate"
                    and item.optional_vars is None
                ):
                    raise ValueError("Only numpy.errstate is supported")
        if isinstance(node, FORBIDDEN):
            raise ValueError(f"Forbidden syntax {type(node).__name__} at line {node.lineno}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Private name {node.id} at line {node.lineno}")
        if isinstance(node, ast.Attribute):
            is_numpy = isinstance(node.value, ast.Name) and node.value.id == "np"
            allowed = NUMPY_NAMES | NUMPY_ALIASES.keys() if is_numpy else ARRAY_MEMBERS
            if node.attr not in allowed or not isinstance(node.ctx, ast.Load):
                raise ValueError(f"Forbidden attribute {node.attr} at line {node.lineno}")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise ValueError(f"Decorated function at line {node.lineno}")
    return compile(tree, "<model-drawing>", "exec")


def numeric_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and (name == "numpy" or name.startswith("numpy.")):
        return builtins.__import__(name, globals, locals, fromlist, level)
    raise ImportError(f"Unexpected lazy dependency: {name}")


def draw(path, low, high):
    safe = {name: getattr(builtins, name) for name in BUILTINS}
    safe["__import__"] = numeric_import
    safe["hasattr"] = lambda obj, attr: attr in ARRAY_MEMBERS and hasattr(obj, attr)
    names = {name: getattr(np, name) for name in NUMPY_NAMES}
    env = {"__builtins__": safe, "np": SimpleNamespace(**names, **NUMPY_ALIASES)}
    exec(audit(path.read_text(encoding="utf-8")), env)
    grid = np.asarray(env["draw"]())
    if grid.ndim != 2 or grid.shape[0] != 513 or not low <= grid.shape[1] <= high:
        raise ValueError(f"Expected a 513 x T grid with {low} <= T <= {high}, got {grid.shape}")
    if not np.issubdtype(grid.dtype, np.floating) or not np.isfinite(grid).all():
        raise ValueError("Expected finite floating-point dB values")
    if grid.min() < -80 or not -80 < grid.max() <= 0:
        raise ValueError("Expected a non-silent spectrogram in [-80,0] dB")
    return grid.astype(np.float32)


if __name__ == "__main__":
    if sys.platform.startswith("linux"):
        import resource

        for kind, limit in [
            (resource.RLIMIT_AS, 4 * 1024**3),
            (resource.RLIMIT_FSIZE, 32 * 1024**2),
            (resource.RLIMIT_CORE, 0),
        ]:
            _, hard = resource.getrlimit(kind)
            bound = limit if hard == resource.RLIM_INFINITY else min(hard, limit)
            resource.setrlimit(kind, (bound, bound))
    source, target, low, high = sys.argv[1:]
    np.save(target, draw(Path(source), int(low), int(high)), allow_pickle=False)
