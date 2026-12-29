"""한국 법률 선택형 문항용 평가 하네스."""

import re
import sys

__version__ = "1.0.0"

# tools.py is a pinned classic file. Keep its article_of() and two capture
# groups, but anchor the pattern so a malformed branch cannot select its parent.
from . import tools

tools._ARTICLE_RE = re.compile(
    r"제?\s*(\d{1,4})\s*조?(?:\s*(?:의|-)\s*([1-9]\d?))?"
    r"(?:\s*제?\d+항)?(?:\s*제?\d+호)?\Z"
)

if sys.version_info[:2] == (3, 11):
    from ._compat311 import load_search
    load_search()
