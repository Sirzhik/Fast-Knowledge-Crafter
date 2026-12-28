from importlib import import_module
from importlib.metadata import entry_points
from types import ModuleType

from .base import BaseModule


def get_module(name: str) -> ModuleType:
    matches = entry_points(group='fkc.modules', name=name)
    if not matches:
        raise ValueError(f'Module {name!r} is not installed')
    if len(matches) != 1:
        raise ValueError(f'Multiple modules registered with name {name!r}')
    module_class = next(iter(matches)).load()
    if not isinstance(module_class, type) or not issubclass(module_class, BaseModule):
        raise TypeError(f'Module {name!r} must be a subclass of BaseModule')
    module = import_module(module_class.__module__)
    if not callable(getattr(module, 'create_module', None)):
        raise TypeError(f'Module {name!r} must define create_module')
    return module
