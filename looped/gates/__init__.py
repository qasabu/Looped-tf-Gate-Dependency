"""Gates on the looped state update. One gate per file; the file name is the gate's name.

To add a gate, create looped/gates/<name>.py with one subclass of Gate (see README.md).
Nothing has to be registered: the functions below find the files in this folder.
"""

import importlib
import inspect
from pathlib import Path

from looped.gates.base import Gate


def available_gates() -> list[str]:
    """The names of all gate files in this folder, sorted."""
    files = Path(__file__).parent.glob("*.py")
    return sorted(f.stem for f in files if f.stem not in ("base", "__init__"))


def build_gate(name: str, d_model: int) -> Gate:
    """Import looped/gates/<name>.py and instantiate the single Gate subclass defined in it."""
    if name not in available_gates():
        raise ValueError(f"Unknown gate '{name}'. Available gates: {', '.join(available_gates())}")
    module = importlib.import_module(f"looped.gates.{name}")
    gate_classes = [
        cls for cls in vars(module).values()
        if inspect.isclass(cls) and issubclass(cls, Gate) and cls.__module__ == module.__name__
    ]
    if len(gate_classes) != 1:
        found = ", ".join(cls.__name__ for cls in gate_classes) or "none"
        raise ValueError(
            f"looped/gates/{name}.py must define exactly one subclass of Gate, but defines "
            f"{len(gate_classes)} ({found})."
        )
    return gate_classes[0](d_model)
