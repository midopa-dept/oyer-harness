"""Load the frozen search module on 3.11, before PEP 701 allowed quote reuse."""
import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path


def compatible_source(source):
    return source.replace('if "shelf2_first_chunk" in self.meta else',
                          "if 'shelf2_first_chunk' in self.meta else")


class SearchLoader(SourceFileLoader):
    def get_code(self, fullname):
        # Compile directly from the package, never cache a transformed .pyc.
        return self.source_to_code(compatible_source(self.get_source(fullname)), self.path)


def load_search():
    name = __package__ + ".search"
    if name in sys.modules:
        return
    path = str(Path(__file__).with_name("search.py"))
    loader = SearchLoader(name, path)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    sys.modules[name] = module
    sys.modules[__package__].search = module
