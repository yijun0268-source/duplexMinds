"""Use the reviewed DPO prompt; forbid only the backbrain during probes."""

from functools import lru_cache
import sys

from opcr_full.paths import ROOT


@lru_cache(maxsize=1)
def prompt_template():
    sys.path.insert(0, str(ROOT / "DPO"))
    from prompt_v2 import _template

    return _template()
