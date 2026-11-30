"""Access to FAgent (DSL, data workspace, residual basis). FAgent is not a pip package: clone it next to this
repository (../FAgent) or point FAGENT_PATH at a checkout."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_path = Path(os.environ.get("FAGENT_PATH", Path(__file__).resolve().parents[2] / "FAgent"))
if str(_path) not in sys.path:
    sys.path.insert(0, str(_path))

from fagent import config, dsl  # noqa: E402,F401
from fagent.marginal import Basis  # noqa: E402,F401
from fagent.workspace import make_workspace  # noqa: E402,F401
