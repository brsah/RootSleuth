"""Web page: sign in, then the menu and the chosen page.

The API checks what each role may do. The pages only hide what a role can't use.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import httpx
import streamlit as st

from copilot.ui import alerts, art, pages
from copilot.ui.client import ApiClient, SignedOut
from copilot.ui.common import can_write, show

STYLE = Path(__file__).with_name("style.css")
# name: (label, icon, page)
PAGES: dict[str, tuple[str, str, Callable[[ApiClient], None]]] = {
    "dashboard": ("Dashboard", "space_dashboard", pages.dashboard),
    "alerts": ("Alerts", "notifications", alerts.alert_list),
    "investigations": ("Investigations", "troubleshoot", pages.investigations),
    "reviews": ("Reviews", "rate_review", pages.reviews),
    "services": ("Service map", "account_tree", pages.services),
    "knowledge": ("Knowledge", "menu_book", pages.knowledge),
    "audit": ("Audit trail", "history", pages.audit),
}


def sign_in() -> None:
    client = ApiClient(
        os.environ.get("API_URL", "http://localhost:8000"),
        visitor=st.context.headers.get("X-Forwarded-For", ""),
    )
    demo = client.demo_account()
    with st.container(key="sign-in"):
        picture, side = st.columns([11, 9])
    with picture, st.container(key="sign-in-picture"):
        st.html(art.hero())
    with side, st.container(key="sign-in-form"):
        st.header("Sign in")
        used_demo = False
        if demo:
            used_demo = st.button(
                "Use demo login", type="primary", icon=":material/login:", width="stretch"
            )
            st.html('<div class="or">or use your account</div>')
        with st.form("sign-in-account"):
            username = st.text_input("Username", autocomplete="username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", width="stretch")
        if used_demo and demo:
            username, password = demo["username"], demo["password"]
        elif not submitted:
            return
        try:
            st.session_state.user = client.sign_in(username, password)
        except RuntimeError as exc:
            st.error(str(exc))
            return
        st.session_state.client = client
    st.rerun()


def sidebar(client: ApiClient, current: str) -> None:
    with st.sidebar:
        st.html(art.brand())
        with st.container(key="menu"):
            for name, (label, icon, _) in PAGES.items():
                st.button(
                    label,
                    key=f"menu-{name}",
                    icon=f":material/{icon}:",
                    on_click=show,
                    args=(name,),
                    type="secondary" if name == current else "tertiary",
                    width="stretch",
                )
        with st.container(key="account"):
            st.text(f"Signed in as {st.session_state.user['username']}")
            if st.button("Sign out", icon=":material/logout:", width="stretch"):
                client.sign_out()
                raise SignedOut


def main() -> None:
    st.set_page_config(
        page_title="RootSleuth", page_icon=":material/search_insights:", layout="wide"
    )
    st.html(STYLE)
    try:
        if "user" not in st.session_state:
            sign_in()
            return
        client: ApiClient = st.session_state.client
        alert_id = st.query_params.get("alert")
        page = st.query_params.get("page", "alerts" if alert_id else "dashboard")
        new = page == alerts.NEW and can_write()
        if page not in PAGES:
            page = "alerts"
        sidebar(client, page)
        if new:
            alerts.new_alert(client)
        elif page == "alerts" and alert_id:
            alerts.alert_page(client, alert_id, st.query_params.get("run"))
        else:
            PAGES[page][2](client)
    except SignedOut:
        st.session_state.clear()
        st.rerun()
    except httpx.HTTPError:
        st.error("The API can't be reached. Start it with `make up`.")
    except RuntimeError as exc:
        st.error(str(exc))


main()
