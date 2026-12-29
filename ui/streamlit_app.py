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
pages = {  # made new for every run: two visitors with the same page objects get "This page cannot be called directly"
    "home": st.Page(views / "home.py", title="Home", icon=":material/home:", default=True),
    "consultation": st.Page(views / "consultation.py", title="New consultation", icon=":material/mic:"),
    "review": st.Page(views / "review.py", title=f"Notes to approve ({to_review})" if to_review else "Notes to approve",
                      icon=":material/fact_check:"),
    "reports": st.Page(views / "reports.py", title="Lab reports", icon=":material/lab_panel:"),
    "patients": st.Page(views / "patients.py", title="Patients", icon=":material/group:"),
}
if shared.DEMO_MODE:
    pages["how"] = st.Page(views / "how.py", title="How it works", icon=":material/account_tree:")
shared.PAGES.update(pages)  # for the buttons that lead to another page
if SHOW_SYSTEM_PAGE:
    pages["system"] = st.Page(views / "system.py", title="System", icon=":material/monitoring:")

page = st.navigation(list(pages.values()))
shared.follow_navigation(page)
shared.sidebar()
if page != pages["home"]:  # Home says first what CliniScan is, and shows this below
    shared.demo_banner()
page.run()
