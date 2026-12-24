"""Load topology, changes, runbooks and incidents into Neo4j."""

from __future__ import annotations

from collections.abc import Sequence

from copilot.graph import queries
from copilot.graph.client import GraphClient
from copilot.scenarios.format import Change, PastIncident, Runbook, Topology


def create_constraints(graph: GraphClient) -> None:
    for statement in queries.CONSTRAINTS:
        graph.write(statement)


def load_topology(graph: GraphClient, topology: Topology) -> None:
    graph.write(
        queries.MERGE_SERVICES,
        system=topology.system,
        rows=[service.model_dump(exclude={"depends_on"}) for service in topology.services],
    )
    graph.write(
        queries.MERGE_DATABASES,
        system=topology.system,
        rows=[database.model_dump() for database in topology.databases],
    )
    rows = [
        {"source": service.name, "target": target}
        for service in topology.services
        for target in service.depends_on
    ]
    graph.write(queries.MERGE_DEPENDENCIES, system=topology.system, rows=rows)


def load_changes(
    graph: GraphClient, system: str, scenario_id: str, changes: Sequence[Change]
) -> None:
    """Replace the changes of one scenario."""
    graph.write(queries.DELETE_CHANGES, scenario_id=scenario_id)
    for kind, query in (
        ("deployment", queries.CREATE_DEPLOYMENTS),
        ("config", queries.CREATE_CONFIG_CHANGES),
    ):
        rows = [
            {
                "id": f"{scenario_id}:{change.id}",
                "service": change.service,
                "version": change.version,
                "description": change.description,
                "at": change.at.isoformat(),
            }
            for change in changes
            if change.kind == kind
        ]
        if rows:
            graph.write(query, system=system, scenario_id=scenario_id, rows=rows)


def load_runbooks(graph: GraphClient, system: str, runbooks: Sequence[Runbook]) -> None:
    rows = [{"id": r.id, "title": r.title, "services": r.services} for r in runbooks]
    graph.write(queries.MERGE_RUNBOOKS, system=system, rows=rows)


def load_incidents(
    graph: GraphClient, system: str, incidents: Sequence[PastIncident], *, replace: bool = False
) -> None:
    rows = [
        {
            "id": i.id,
            "title": i.title,
            "at": i.at.isoformat(),
            "service": i.service,
            "fault_type": i.fault_type,
            "affected": i.affected,
        }
        for i in incidents
    ]
    if replace:
        graph.write(queries.DELETE_INCIDENTS_EXCEPT, keep=[row["id"] for row in rows])
    graph.write(queries.MERGE_INCIDENTS, system=system, rows=rows)
