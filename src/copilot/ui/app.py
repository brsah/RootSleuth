"""Web page: sign in, then the menu and the chosen page.

The API checks what each role may do. The pages only hide what a role can't use.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import httpx
import streamlit as st

from copilot.ui import alerts, pages
from copilot.ui.client import ApiClient, SignedOut
from copilot.ui.common import can_write, show

REPOSITORY = "https://github.com/brsah/RootSleuth"
PAGES: dict[str, tuple[str, Callable[[ApiClient], None]]] = {
    "dashboard": ("Dashboard", pages.dashboard),
    "alerts": ("Alerts", alerts.alert_list),
    "investigations": ("Investigations", pages.investigations),
    "reviews": ("Reviews", pages.reviews),
    "services": ("Service map", pages.services),
    "knowledge": ("Knowledge", pages.knowledge),
    "audit": ("Audit trail", pages.audit),
}


def sign_in() -> None:
    client = ApiClient(
        os.environ.get("API_URL", "http://localhost:8000"),
        visitor=st.context.headers.get("X-Forwarded-For", ""),
    )
    demo = client.demo_account()
    _, middle, _ = st.columns([1, 2, 1])
    with middle, st.container(border=True):
        st.title("RootSleuth")
        st.write("AI agents that find the root cause of incidents in a 15-service online shop.")
        used_demo = False
        if demo:
            st.caption("Public demo with simulated incidents. Read-only account:")
            st.code(f"{demo['username']} / {demo['password']}", language=None)
            used_demo = st.button("Use demo login", type="primary", width="stretch")
        with st.form("sign-in"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", width="stretch")
        st.caption(f"[Code on GitHub]({REPOSITORY})")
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
    user = st.session_state.user
    with st.sidebar:
        st.title("RootSleuth")
        for name, (label, _) in PAGES.items():
            st.button(
                label,
                key=f"menu-{name}",
                on_click=show,
                args=(name,),
                type="secondary" if name == current else "tertiary",
                width="stretch",
            )
        st.divider()
        st.caption("Signed in as")
        st.text(f"{user['username']} ({'read and write' if can_write() else 'read only'})")
        if st.button("Sign out", width="stretch"):
            client.sign_out()
            raise SignedOut
        st.caption(f"[Code on GitHub]({REPOSITORY})")


def main() -> None:
    st.set_page_config(page_title="RootSleuth", layout="wide")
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
            PAGES[page][1](client)
    except SignedOut:
        st.session_state.clear()
        st.rerun()
    except httpx.HTTPError:
        st.error("The API can't be reached. Start it with `make up`.")
    except RuntimeError as exc:
        st.error(str(exc))


main()
