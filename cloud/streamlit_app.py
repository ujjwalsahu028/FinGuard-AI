"""Streamlit Community Cloud entrypoint for the read-only synthetic demo."""

import runpy
import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cloud.demo_assets import read_demo_assets


try:
    assets = read_demo_assets(ROOT)
except (OSError, ValueError):
    st.error("The synthetic demo files could not be verified. Please contact the app owner.")
    st.stop()

runpy.run_path(str(ROOT / "app.py"), init_globals={"PUBLIC_DEMO_ASSETS": assets})
