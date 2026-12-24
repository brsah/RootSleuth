"""All Cypher used by the project. Always parameterized, never built from strings."""

from __future__ import annotations

from typing import LiteralString

# --- Schema -----------------------------------------------------------------

CONSTRAINTS: tuple[LiteralString, ...] = (
    "CREATE CONSTRAINT service_key IF NOT EXISTS "
    "FOR (n:Service) REQUIRE (n.system, n.name) IS UNIQUE",
    "CREATE CONSTRAINT database_key IF NOT EXISTS "
    "FOR (n:Database) REQUIRE (n.system, n.name) IS UNIQUE",
    "CREATE CONSTRAINT team_key IF NOT EXISTS FOR (n:Team) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT deployment_key IF NOT EXISTS FOR (n:Deployment) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT config_change_key IF NOT EXISTS FOR (n:ConfigChange) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT incident_key IF NOT EXISTS FOR (n:Incident) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT root_cause_key IF NOT EXISTS "
    "FOR (n:RootCause) REQUIRE (n.service, n.fault_type) IS UNIQUE",
    "CREATE CONSTRAINT runbook_key IF NOT EXISTS FOR (n:Runbook) REQUIRE n.id IS UNIQUE",
    "CREATE INDEX deployment_scenario IF NOT EXISTS FOR (n:Deployment) ON (n.scenario_id)",
    "CREATE INDEX config_change_scenario IF NOT EXISTS FOR (n:ConfigChange) ON (n.scenario_id)",
)

# --- Ingestion --------------------------------------------------------------

MERGE_SERVICES: LiteralString = """
UNWIND $rows AS row
MERGE (s:Service {system: $system, name: row.name})
SET s.description = row.description
MERGE (t:Team {name: row.team})
MERGE (t)-[:OWNS]->(s)
"""

MERGE_DATABASES: LiteralString = """
UNWIND $rows AS row
MERGE (d:Database {system: $system, name: row.name})
SET d.description = row.description
"""

MERGE_DEPENDENCIES: LiteralString = """
UNWIND $rows AS row
MATCH (a:Service {system: $system, name: row.source})
MATCH (b {system: $system, name: row.target})
WHERE b:Service OR b:Database
MERGE (a)-[:DEPENDS_ON]->(b)
"""

DELETE_CHANGES: LiteralString = """
MATCH (c {scenario_id: $scenario_id})
WHERE c:Deployment OR c:ConfigChange
DETACH DELETE c
"""

CREATE_DEPLOYMENTS: LiteralString = """
UNWIND $rows AS row
MATCH (s:Service {system: $system, name: row.service})
CREATE (c:Deployment {id: row.id, scenario_id: $scenario_id,
                      version: row.version, description: row.description})
CREATE (c)-[:CHANGED {at: datetime(row.at)}]->(s)
"""

CREATE_CONFIG_CHANGES: LiteralString = """
UNWIND $rows AS row
MATCH (s:Service {system: $system, name: row.service})
CREATE (c:ConfigChange {id: row.id, scenario_id: $scenario_id,
                        version: row.version, description: row.description})
CREATE (c)-[:CHANGED {at: datetime(row.at)}]->(s)
"""

MERGE_RUNBOOKS: LiteralString = """
UNWIND $rows AS row
MERGE (r:Runbook {id: row.id})
SET r.title = row.title
WITH r, row
UNWIND row.services AS name
MATCH (s:Service {system: $system, name: name})
MERGE (r)-[:APPLIES_TO]->(s)
"""

MERGE_INCIDENTS: LiteralString = """
UNWIND $rows AS row
MERGE (i:Incident {id: row.id})
SET i.title = row.title, i.at = datetime(row.at)
MERGE (c:RootCause {service: row.service, fault_type: row.fault_type})
MERGE (i)-[:CAUSED_BY]->(c)
WITH i, row
UNWIND row.affected AS name
MATCH (s:Service {system: $system, name: name})
MERGE (i)-[:AFFECTED]->(s)
"""

DELETE_INCIDENTS_EXCEPT: LiteralString = """
MATCH (i:Incident) WHERE NOT i.id IN $keep DETACH DELETE i
"""

# --- Read-only queries used by the tools and the API ---------------------------

PING: LiteralString = "RETURN 1 AS ok"

LIST_SERVICES: LiteralString = """
MATCH (n {system: $system}) WHERE n:Service OR n:Database
RETURN n.name AS name ORDER BY name
"""

SERVICE_MAP: LiteralString = """
MATCH (n {system: $system}) WHERE n:Service OR n:Database
OPTIONAL MATCH (team:Team)-[:OWNS]->(n)
OPTIONAL MATCH (n)-[:DEPENDS_ON]->(d)
WITH n, team, d ORDER BY d.name
RETURN n.name AS name, CASE WHEN n:Database THEN 'database' ELSE 'service' END AS kind,
       team.name AS team, collect(d.name) AS depends_on
ORDER BY name
"""

DEPENDENCIES: LiteralString = """
MATCH (n {system: $system, name: $service}) WHERE n:Service OR n:Database
OPTIONAL MATCH (team:Team)-[:OWNS]->(n)
OPTIONAL MATCH path = (n)-[:DEPENDS_ON*1..3]->(d)
WITH n, team, d, min(length(path)) AS hops
RETURN n.name AS service, team.name AS team, d.name AS dependency,
       CASE WHEN d:Database THEN 'database' ELSE 'service' END AS kind, hops
ORDER BY hops, dependency
"""

BLAST_RADIUS: LiteralString = """
MATCH (n {system: $system, name: $service}) WHERE n:Service OR n:Database
OPTIONAL MATCH path = (up:Service)-[:DEPENDS_ON*1..4]->(n)
WITH n, up, min(length(path)) AS hops
RETURN n.name AS service, up.name AS affected, hops
ORDER BY hops, affected
"""

RECENT_CHANGES: LiteralString = """
MATCH (c {scenario_id: $scenario_id})-[r:CHANGED]->(s:Service {system: $system})
WHERE (c:Deployment OR c:ConfigChange)
  AND r.at >= datetime($start) AND r.at <= datetime($end)
  AND ($service IS NULL OR s.name = $service)
RETURN c.id AS id, labels(c)[0] AS kind, s.name AS service, toString(r.at) AS at,
       c.version AS version, c.description AS description
ORDER BY r.at DESC LIMIT $limit
"""

CHANGE_BY_ID: LiteralString = """
MATCH (c {scenario_id: $scenario_id, id: $id})-[r:CHANGED]->(s:Service)
WHERE c:Deployment OR c:ConfigChange
RETURN c.id AS id, labels(c)[0] AS kind, s.name AS service, toString(r.at) AS at,
       c.version AS version, c.description AS description
"""
