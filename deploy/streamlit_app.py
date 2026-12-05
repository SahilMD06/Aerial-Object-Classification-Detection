"""
Streamlit Community Cloud entry point.

Community Cloud installs the dependency files that sit next to the entry
point, so this folder holds a slim, CPU-only requirements.txt for hosting
(no Jupyter, no CUDA). This file just runs the real app (../app.py) with the
project root as the working directory.

Main file path to use when deploying:  deploy/streamlit_app.py
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
