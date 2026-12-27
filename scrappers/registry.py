from importlib import import_module
from importlib.metadata import entry_points
from types import ModuleType

from .base import BaseScrapper


def get_scrapper(name: str) -> ModuleType:
    matches = entry_points(group='fkc.scrappers', name=name)
    if not matches:
        raise ValueError(f'Scrapper {name!r} is not installed')
    if len(matches) != 1:
        raise ValueError(f'Multiple scrappers registered with name {name!r}')
    scrapper = next(iter(matches)).load()
    if not isinstance(scrapper, type) or not issubclass(scrapper, BaseScrapper):
        raise TypeError(f'Scrapper {name!r} must be a subclass of BaseScrapper')
    module = import_module(scrapper.__module__)
    if not callable(getattr(module, 'create_scrapper', None)):
        raise TypeError(f'Scrapper {name!r} must define create_scrapper')
    return module
