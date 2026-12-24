"""Fixtures for tests that need real databases.

Use throwaway databases: the tests delete and reload data.

    TEST_DATABASE_URL     account that may create tables, role `copilot_ro` must exist
    TEST_DATABASE_RO_URL  the read-only account
    TEST_NEO4J_URI, TEST_NEO4J_PASSWORD
"""

from __future__ import annotations

import contextlib
import os
import shutil
import socket
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import make_url, text

from copilot.config import ROOT, Settings
from copilot.services import Services

SCENARIOS = ("syn-004", "syn-019", "syn-021")  # a wrong setting, a bad release, no fault


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if "integration" in item.path.parts:
            item.add_marker(pytest.mark.integration)


class Proxy:
    """Forwards TCP to a database until `stop` cuts every connection, like a crash would."""

    def __init__(self, host: str, port: int) -> None:
        self._target = (host, port)
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port: int = self._listener.getsockname()[1]
        self._open: list[socket.socket] = []
        self._stopped = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while not self._stopped:
            try:
                client, _ = self._listener.accept()
                server = socket.create_connection(self._target, timeout=5)
            except OSError:
                return
            server.settimeout(None)
            self._open += [client, server]
            for source, target in ((client, server), (server, client)):
                threading.Thread(target=self._copy, args=(source, target), daemon=True).start()

    def _copy(self, source: socket.socket, target: socket.socket) -> None:
        try:
            while data := source.recv(65536):
                target.sendall(data)
        except OSError:
            pass
        for side in (source, target):
            side.close()

    def stop(self) -> None:
        self._stopped = True
        for one in (self._listener, *self._open):
            with contextlib.suppress(OSError):
                one.shutdown(socket.SHUT_RDWR)
            one.close()


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    names = ("TEST_DATABASE_URL", "TEST_DATABASE_RO_URL", "TEST_NEO4J_URI")
    values = [os.environ.get(name, "") for name in names]
    if not all(values):
        pytest.skip(f"Set {', '.join(names)} to run the integration tests")
    root = tmp_path_factory.mktemp("scenarios")
    for name in SCENARIOS:
        shutil.copytree(ROOT / "scenarios" / "dev" / name, root / "dev" / name)
    return Settings(
        database_url=values[0],
        database_ro_url=values[1],
        neo4j_uri=values[2],
        neo4j_password=os.environ.get("TEST_NEO4J_PASSWORD", ""),
        llm_provider="offline",
        embedding_provider="hash",
        scenarios_dir=root,
        db_timeout_s=10,
    )


@pytest.fixture(scope="session")
def services(settings: Settings) -> Iterator[Services]:
    from alembic import command
    from alembic.config import Config

    before = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = settings.database_url
    try:
        command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    finally:
        os.environ.pop("DATABASE_URL")
        if before:
            os.environ["DATABASE_URL"] = before
    value = Services(settings)
    tables = "log_templates, raw_logs, runbooks, past_incidents, investigations, reviews"
    with value.writer.begin() as connection:
        connection.execute(text(f"TRUNCATE {tables} CASCADE"))
    value.seed()
    for name in SCENARIOS:
        value.ingest_scenario(name)
    yield value
    value.close()


@pytest.fixture
def behind_proxy(
    settings: Settings, services: Services
) -> Iterator[Callable[[str], tuple[Services, Proxy]]]:
    """Copies of the services whose `postgres` or `neo4j` connection a test can cut."""
    opened: list[tuple[Services, Proxy]] = []

    def build(database: str) -> tuple[Services, Proxy]:
        changes: dict[str, Any]
        if database == "postgres":
            url = make_url(settings.database_ro_url)
            proxy = Proxy(url.host or "127.0.0.1", url.port or 5432)
            moved = url.set(host="127.0.0.1", port=proxy.port)
            changes = {"database_ro_url": moved.render_as_string(hide_password=False)}
        else:
            host, port = settings.neo4j_uri.split("://")[1].split(":")
            proxy = Proxy(host, int(port))
            changes = {"neo4j_uri": f"bolt://127.0.0.1:{proxy.port}"}
        copy = Services(settings.model_copy(update=changes))
        opened.append((copy, proxy))
        return copy, proxy

    yield build
    for copy, proxy in opened:
        proxy.stop()
        copy.close()


@pytest.fixture
def scenario_copy(settings: Settings) -> Iterator[Callable[[str, str], Path]]:
    """Copies a scenario under a new name so that a test can change its files."""
    made: list[Path] = []

    def copy(source: str, name: str) -> Path:
        target = settings.scenarios_dir / "dev" / name
        shutil.copytree(settings.scenarios_dir / "dev" / source, target)
        made.append(target)
        return target

    yield copy
    for path in made:
        shutil.rmtree(path)
