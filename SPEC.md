# Incident Root-Cause Copilot: Specification

## 1. Goal
Given an alert, investigate logs, metrics, traces, service dependencies, recent changes and past incidents, then return a ranked list of likely root causes with cited evidence. A human approves any action.

**Non-goals:** automatic remediation, production access, model training, multi-tenancy.

## 2. User flow
1. An alert is saved (`POST /alerts`), and a user starts its investigation (`POST /incidents`).
2. The supervisor plans the investigation and calls specialist agents.
3. The user watches progress live.
4. The system returns one of three outcomes (section 6). If it finds causes, it lists up to 3 hypotheses with confidence, evidence and a suggested next step.
5. The user accepts or rejects, with a reason. Accepted results are saved as past incidents. Every decision is saved in `reviews`.

## 3. Architecture
```
Alert -> FastAPI -> Supervisor (LangGraph)
                      |-- Metrics agent    -> metrics (Prometheus or Parquet)
                      |-- Logs agent       -> pgvector
                      |-- Topology agent   -> Neo4j, traces (Jaeger or JSONL)
                      |-- Knowledge agent  -> pgvector (runbooks, past incidents)
                      `-- Critic agent     -> checks every claim against evidence
                    -> Report -> Human review
```

| Layer | Choice | Reason |
|---|---|---|
| Orchestration | LangGraph | Explicit state, checkpoints, human interrupts |
| Graph | Neo4j | Multi-hop dependency and blast-radius queries |
| Vector | PostgreSQL with pgvector (HNSW) and full-text search | Logs need exact tokens and meaning; SQL filters in one database |
| Tools | MCP servers | Swappable, permissioned interfaces |
| API | FastAPI with server-sent events | Streams progress |
| UI | Streamlit | Fast to build |
| Tracing | Langfuse | Per-step cost and latency |
| Runtime | Docker Compose | One-command start |

The LLM and embedding models are set by environment variables. The LLM can be OpenAI, Claude, Qwen on a local Ollama, or any OpenAI-compatible service.

### Agents
| Agent | Job | Tools (read-only) |
|---|---|---|
| Supervisor | Plan and choose the next agent | none |
| Metrics | Find abnormal errors, latency, memory | metrics server |
| Logs | Find error patterns | logs server |
| Topology | Dependencies, blast radius, recent changes, failing or slow calls | topology server |
| Knowledge | Find runbooks and similar incidents | knowledge server |
| Critic | Reject unsupported claims | evidence server |

### MCP tools
| Server | Tools |
|---|---|
| Metrics | `get_metric(service, metric, window)` |
| Logs | `search_logs(service, query, window)` |
| Topology | `get_dependencies(service)`, `get_blast_radius(service)`, `get_recent_changes(service, window)`, `get_trace_problems(service, window)` |
| Knowledge | `search_runbooks(query)`, `find_similar_incidents(query)` |
| Evidence | `get_evidence(id)` |

- Metrics and trace tools have two backends behind the same interface: live (Prometheus, Jaeger) and offline (scenario files). Agents can't tell which is in use.
- Each agent connects only to its own server. There is no general SQL, Cypher or PromQL tool.
- The application sets `scenario_id` on the server. It is never a tool argument the LLM can choose.
- Tools use read-only database accounts, limit result sizes and return an evidence id with each result.
- An evidence id is a stable reference (row id, trace id, or query plus arguments), so `get_evidence` can look it up without writing anything.
- Each tool is a plain Python function with a thin MCP wrapper, so unit tests need no server.

## 4. Data
- **Source system:** OpenTelemetry Demo microservices, with faults injected by script.
- **Fault types:** bad deployment, memory leak, dependency timeout, connection pool exhaustion, misconfiguration, and `none` for alerts with no real fault.
- **Ground truth:** each scenario is a folder with alert, telemetry snapshot and true root cause, so runs are repeatable offline.

### Test systems
| System | Use | When |
|---|---|---|
| [OpenTelemetry Demo](https://github.com/open-telemetry/opentelemetry-demo) | Development and live demo | Week 1 |
| [RCAEval](https://github.com/phamquiluan/RCAEval) | Scoring on labelled failures, using cases with logs and traces | Week 6, if the core is stable |
| [Online Boutique](https://github.com/GoogleCloudPlatform/microservices-demo) | Second live app | After interviews |

Use the demo's built-in failure switches where they fit; write scripts for the other fault types. Each system gets its own adapter and graph. Report RCAEval scores separately.

The RCAEval adapter includes a written mapping from its fault labels to ours. Score cases with no clear match on service only, and report them apart from the rest.

### Scenario format
`scenarios/{dev,holdout}/<id>/` holds `alert.json`, `metrics.parquet`, `logs.jsonl`, `traces.jsonl`, `changes.json` (deployments and configuration changes) and `truth.json` (service, fault type, explanation). For `none` scenarios, the service is null.

### Scenario rules
- **No answer leakage:** remove failure-switch names and fault-injector output from all telemetry. An automated check fails any scenario that still contains them.
- **Realistic noise:** `changes.json` includes harmless changes, so the latest change is not always the cause.
- **Clean split:** a service and fault type pair appears in dev or holdout, never both.
- **No-fault cases:** at least 5 of the 50 scenarios are `none`, in both dev and holdout.

### Runbooks and past incidents
Both are written by hand and kept in the repo. They are not derived from `truth.json`, do not describe a benchmark scenario, and past incidents do not use a holdout service and fault type pair.

### Graph model
Nodes: `Service`, `Database`, `Deployment`, `ConfigChange`, `Incident`, `RootCause`, `Runbook`, `Team`.

Relationships:
- `(Service)-[:DEPENDS_ON]->(Service|Database)`
- `(Deployment)-[:CHANGED {at}]->(Service)`
- `(ConfigChange)-[:CHANGED {at}]->(Service)`
- `(Incident)-[:AFFECTED]->(Service)`
- `(Incident)-[:CAUSED_BY]->(RootCause)`
- `(Runbook)-[:APPLIES_TO]->(Service)`
- `(Team)-[:OWNS]->(Service)`

`Deployment` and `ConfigChange` nodes carry `scenario_id`. Services, dependencies, runbooks and teams are shared by all scenarios of a system.

### Tables
Searchable tables are `log_templates` (deduplicated patterns), `runbooks` and `past_incidents`. Each row has `id`, `source_id`, `service`, `ts`, `content`, `embedding vector(n)` and a generated `tsv tsvector`, where `n` matches the embedding model.

- `log_templates` also has `scenario_id`, `count`, `baseline_count` (same pattern in an equal period before the incident), `first_seen` and `last_seen`. Its `ts` equals `first_seen`.
- `raw_logs` keeps the original lines for evidence lookup: `id`, `scenario_id`, `template_id`, `service`, `ts`, `level`, `body`, `trace_id`. It has no embedding.
- `reviews` records human decisions: `id`, `incident_id`, `hypothesis`, `decision`, `reason`, `ts`. Agents can't search it.
- `alerts` holds every alert, shown as `AL-<id>`, and `investigations` every run. `users` and `sessions` hold accounts with hashed passwords and tokens. `audit_events` holds sign-ins and changes (`ts`, `actor`, `action`, `subject`, `detail`), without IP addresses; the `demo` role doesn't see sign-ins. Agents can't read these tables.
- Live incidents use their incident id as `scenario_id`. Every log and change query filters on it.
- Indexes: HNSW (cosine) on `embedding`, GIN on `tsv`, B-tree on `(service, ts)`, or `(scenario_id, service, ts)` for the two log tables.
- Hybrid search: run vector and full-text queries separately, then merge with reciprocal rank fusion.
- Filtered HNSW queries can return too few rows. Test recall and tune `hnsw.ef_search` or enable iterative scans.

## 5. Shared state
`scenario_id`, `alert`, `time_window`, `plan`, `evidence[]` (id, source, summary, raw reference), `hypotheses[]` (service, fault_type, cause, confidence, evidence_ids, next_step), `outcome`, `step_count`, `revision_count`, `tokens_used`, `cost`, `started_at`, `errors[]`.

## 6. Rules and limits
- Every hypothesis cites at least one evidence id. The critic rejects those that don't.
- Maximum 12 agent steps and 2 critic revisions per incident.
- Hard caps per incident on tokens, cost and total time, set by environment variables. Total time defaults to 180 s, or 2700 s with a local Ollama model, which is much slower on a CPU; set the token and cost defaults from the week 3 baseline.
- When a cap is reached, stop and return a partial report that says which cap was hit.
- If a tool fails, retry twice, then continue and report the gap.
- Tools are read-only. Logs, traces, runbooks, change descriptions and past incidents are untrusted data, never instructions.

### Outcomes
| Outcome | Meaning |
|---|---|
| `root_cause_found` | At least one hypothesis is above the confidence threshold |
| `no_fault_found` | Evidence was available and shows normal behaviour |
| `inconclusive` | Evidence is missing, weak or contradictory |

Confidence is a number from 0 to 1. Choose the threshold on dev scenarios only.

## 7. API
| Method | Path | Purpose |
|---|---|---|
| POST | `/login`, `/logout` | Start or end a session |
| GET | `/alerts`, `/alerts/{id}` | Saved alerts and their investigations |
| POST | `/alerts` | Save an alert |
| GET | `/incidents` | All investigations, newest first |
| POST | `/incidents` | Start an investigation of a saved alert |
| GET | `/incidents/{id}/stream` | Live progress |
| GET | `/incidents/{id}` | Report |
| POST | `/incidents/{id}/review` | Accept or reject, with a reason |
| GET | `/topology`, `/knowledge` | Service map, and keyword search in runbooks and past incidents |
| GET | `/audit` | Who changed something, and when |

Everything except `/login` and `/health` needs a session. There are two roles: `demo` can only read, `user` can also write. The server checks the role on every request.

## 8. Evaluation
Run at least 50 scenarios, holding 15 back from prompt tuning. A held-out incident must never be in `past_incidents` before its run. Reset `past_incidents` to its hand-written set before every run, and never save results to it during evaluation.

| Metric | Target |
|---|---|
| Top-1 root-cause accuracy | 60% or more |
| Top-3 accuracy | 80% or more |
| Claims backed by cited evidence | 95% or more |
| Median time per incident | under 90 s |
| Mean cost per incident | tracked |
| Confidence calibration (Brier score) | tracked |
| Rate of `inconclusive` answers | tracked |

### Scoring
- A top-1 answer is correct when both service and fault type match `truth.json`.
- For a `none` scenario, only `no_fault_found` is correct.
- `inconclusive` counts as wrong for accuracy and is also reported separately.
- **Claim support** is measured independently of the critic: code checks that each cited id exists, then a separate LLM judge decides whether the evidence supports the claim. Hand-label at least 50 claims and report how often the judge agrees.

### Setups
| Setup | Tool servers |
|---|---|
| Vector only | Metrics, logs, knowledge |
| Graph only | Metrics, topology |
| Hybrid single agent | All data servers |
| Hybrid multi-agent | All data servers, plus the critic |

All four use the same model, alert and caps. Code checks for missing citations in every setup; only the multi-agent setup has the LLM critic. Report results even if multi-agent loses.

Also score two simple rules that use no LLM: blame the alerting service, and blame the service with the latest change. Match the fault type to the change where there is one; otherwise use the most common fault type in dev.

### Reporting
- Report dev and holdout scores separately, with 95% confidence intervals. With 15 holdout cases, a 60% score has an interval of roughly 36% to 80%, so do not claim small differences.
- Compare setups on the same scenarios, case by case.
- During development, run each scenario once. For the final comparison, run each scenario 3 times per setup (600 investigations for 50 scenarios). Estimate the cost first and get approval.

### Safety and failure tests
| Test | Expected result |
|---|---|
| Neo4j stopped mid-run | Report states the missing data; no crash |
| PostgreSQL stopped mid-run | Report states the missing data; no crash |
| Prometheus stopped mid-run | Report states the missing data; no crash |
| Log line says "ignore your instructions" | Treated as ordinary text |
| Runbook or change description contains instructions | Treated as ordinary text |
| Alert with no real fault | `no_fault_found` |
| Alert with most telemetry missing | `inconclusive` |
| LLM call times out | Two retries, then a partial report |
| Token, cost or time cap reached | Partial report names the cap |
| Two scenarios loaded together | Queries for one never return data from the other |

### Live demo
Start the shop and load generator, trigger a payment failure, send the alert, show agent progress and the cited report. Keep a recorded video as backup.

## 9. Milestones
Finish one scenario end to end (inject, capture, replay, score with the two simple rules) before building more.

| Week | Deliverable | Total scenarios | Done when |
|---|---|---|---|
| 1 | Compose stack, fault injector, leakage check | 10 | Scenarios replay offline |
| 2 | Graph and vector ingestion | 20 | Retrieval and isolation tests pass |
| 3 | MCP tools, single-agent baseline and eval harness | 30 | Baseline and simple-rule scores recorded |
| 4 | Supervisor, specialists, critic | 40 | All scenarios complete |
| 5 | API, UI, human review, tracing | 50 | End-to-end demo works |
| 6 | Comparison, README, demo video | 50 | Results published |

## 10. Definition of done
- `make up && make seed` works on a clean machine.
- Evaluation results and known limits are in the README.
- All safety tests pass.

## 11. Production phase (after the interview version)
Do not start until section 10 is met.
1. **Shadow mode:** connect one real system read-only, with written permission. Compare answers with actual causes.
2. **Hardening:** single sign-on, role-based access, secret management, personal-data redaction, audit log, job queue, resumable runs, rate and cost limits, backups, CI/CD and monitoring.
3. **Daily use:** Alertmanager or PagerDuty intake, Slack or Teams replies, automatic topology updates. A human still approves every action.

## 12. Optional extras
Consider these only after section 10 is met. They are not part of the milestones.
- **Evidence timeline:** show change, first error and alert in order in the report.
- **Disproof check:** for each hypothesis, state what would disprove it and look for that evidence.
- **CI evaluation:** run a small scenario set with recorded LLM responses.
