"""Thin Neo4j wrapper."""

from __future__ import annotations

from typing import Any, LiteralString

from neo4j import READ_ACCESS, Driver, GraphDatabase

from copilot.config import Settings


class GraphClient:
    def __init__(self, driver: Driver) -> None:
        self._driver = driver

    @classmethod
    def from_settings(cls, settings: Settings) -> GraphClient:
        return cls(
            GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
                connection_timeout=settings.db_timeout_s,
                connection_acquisition_timeout=settings.db_timeout_s,
                max_transaction_retry_time=settings.db_timeout_s,
            )
        )

    def read(self, query: LiteralString, **params: Any) -> list[dict[str, Any]]:
        """Run a query in read mode. The server refuses any write made this way."""
        with self._driver.session(default_access_mode=READ_ACCESS) as session:
            return [record.data() for record in session.run(query, params)]

    def write(self, query: LiteralString, **params: Any) -> None:
        """Used by ingestion only, never by tools."""
        with self._driver.session() as session:
            session.run(query, params).consume()

    def close(self) -> None:
        self._driver.close()
