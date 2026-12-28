import sys
from pathlib import Path

import streamlit as st

# Repo root (for the `app` package) and ui/ (for `shared`) must be importable.
# Run from the repo root:  streamlit run ui/streamlit_app.py
UI_DIR = Path(__file__).resolve().parent
for path in (UI_DIR, UI_DIR.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import shared  # noqa: E402
from app.core.config import LIGHT_MODE, SHOW_SYSTEM_PAGE  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.core.memory import use_one_pool  # noqa: E402
from app.db import repository  # noqa: E402

setup_logging()
if LIGHT_MODE:
    use_one_pool()

st.set_page_config(page_title="CliniScan AI", page_icon=str(UI_DIR / "icon.svg"), layout="wide")
shared.load_styles(UI_DIR)
st.logo(str(UI_DIR / "logo.svg"), size="large", icon_image=str(UI_DIR / "icon.svg"))
shared.database()

to_review = repository.count_drafts()
views = UI_DIR / "views"
shared.PAGES.update({
    "home": st.Page(views / "home.py", title="Home", icon=":material/home:", default=True),
    "consultation": st.Page(views / "consultation.py", title="New consultation", icon=":material/mic:"),
    "review": st.Page(views / "review.py", title=f"To review ({to_review})" if to_review else "To review",
                      icon=":material/fact_check:"),
    "reports": st.Page(views / "reports.py", title="Lab reports", icon=":material/lab_panel:"),
    "patients": st.Page(views / "patients.py", title="Patients", icon=":material/group:"),
})
pages = list(shared.PAGES.values())
if SHOW_SYSTEM_PAGE:
    pages.append(st.Page(views / "system.py", title="System", icon=":material/monitoring:"))

page = st.navigation(pages)
shared.follow_navigation(page)
shared.sidebar()
if page != shared.PAGES["home"]:  # Home says first what CliniScan is, and shows this below
    shared.demo_banner()
page.run()
