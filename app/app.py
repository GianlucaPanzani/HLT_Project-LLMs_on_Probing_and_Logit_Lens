"""HLT project interactive demo (issue A5). Run: PYTHONPATH=src streamlit run app/app.py."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Inside a Language Model", page_icon=":material/neurology:", layout="wide")

# Sidebar icons by page name; pages without an entry keep the default icon.
_ICONS = {
    "Home": ":material/home:",
    "Lens_Heatmap": ":material/grid_on:",
    "Probing": ":material/show_chart:",
    "Compression": ":material/compress:",
    "Crossling": ":material/translate:",
    "Linear_vs_MLP": ":material/compare_arrows:",
    "mGPT_UPOS_and_Tokens": ":material/language:",
}

_pages_dir = Path(__file__).parent / "pages"
_page_files = sorted(_pages_dir.glob("[0-9][0-9]_*.py"))
_pages = []
for _path in _page_files:
    _name = _path.stem.split("_", 1)[1]
    _pages.append(
        st.Page(str(_path), title=_name.replace("_", " "), icon=_ICONS.get(_name), default=_name == "Home")
    )
nav = st.navigation(_pages, position="sidebar")
nav.run()
