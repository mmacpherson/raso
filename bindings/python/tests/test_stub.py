"""The type stub of the compiled module names what the module really has.

Parameter names and default values are compared; types cannot be read from a
PyO3 module and are checked by hand against ``src``.
"""

import ast
import inspect
from collections.abc import Callable
from pathlib import Path

import raso._raso as compiled

STUB = Path(compiled.__file__).parent / "_raso.pyi"


def _stub_parameters(node: ast.FunctionDef) -> list[tuple[str, str]]:
    arguments = node.args.args
    first_default = len(arguments) - len(node.args.defaults)
    return [
        (
            argument.arg,
            repr(ast.literal_eval(node.args.defaults[index - first_default]))
            if index >= first_default
            else "required",
        )
        for index, argument in enumerate(arguments)
        if argument.arg not in ("self", "cls")
    ]


def _runtime_parameters(target: Callable[..., object]) -> list[tuple[str, str]]:
    return [
        (
            parameter.name,
            "required"
            if parameter.default is inspect.Parameter.empty
            else repr(parameter.default),
        )
        for parameter in inspect.signature(target).parameters.values()
        if parameter.name not in ("self", "cls")
    ]


def test_stub_matches_the_compiled_module() -> None:
    tree = ast.parse(STUB.read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    exported = {name for name in dir(compiled) if not name.startswith("__")}
    assert set(classes) | set(functions) == exported

    for name, node in functions.items():
        assert _stub_parameters(node) == _runtime_parameters(getattr(compiled, name))

    # The exception and the event class have no constructor to compare.
    assert issubclass(compiled.Interrupted, RuntimeError)
    progress = classes.pop("Progress")
    stub_properties = {n.name for n in progress.body if isinstance(n, ast.FunctionDef)}
    runtime_properties = {m for m in dir(compiled.Progress) if not m.startswith("__")}
    assert stub_properties == runtime_properties
    classes.pop("Interrupted")

    for name, node in classes.items():
        runtime = getattr(compiled, name)
        methods = {
            n.name: n
            for n in node.body
            if isinstance(n, ast.FunctionDef)
            and (n.name == "__new__" or not n.name.startswith("__"))
        }
        constructor = methods.pop("__new__")
        assert _stub_parameters(constructor) == _runtime_parameters(runtime), name
        assert set(methods) == {m for m in dir(runtime) if not m.startswith("__")}, name
        for method, definition in methods.items():
            assert _stub_parameters(definition) == _runtime_parameters(
                getattr(runtime, method)
            ), f"{name}.{method}"
