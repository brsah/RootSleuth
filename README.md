# RootSleuth: Incident Root-Cause Copilot

An alert fires in a system of 15 services. RootSleuth reads the metrics, logs, traces, dependency graph and recent changes, and reports the most likely root cause **with the evidence for each claim**. A person accepts or rejects the answer.

It investigates the [OpenTelemetry Demo](https://github.com/open-telemetry/opentelemetry-demo) (Astronomy Shop) and never changes anything in it.

```mermaid
flowchart LR
  A[Alert] --> S[Supervisor]
  S --> M[Metrics] & L[Logs] & T[Topology] & K[Knowledge]
  M & L & T & K --> S
  S --> C[Critic]
  C -- "no proof: max 2 retries" --> S
  C --> R[Report] --> H[Human review]
  M -. MCP .-> P[(Prometheus)]
  L & K -. MCP .-> V[(PostgreSQL + pgvector)]
  T -. MCP .-> G[(Neo4j + Jaeger)]
```

- **Four specialists** work in parallel, and each one can use only its own [MCP](https://modelcontextprotocol.io) server.
- **Hybrid retrieval**: graph queries for "what depends on what", vector plus full-text search for logs and runbooks.
- **The critic** removes hypotheses that the evidence does not support. Code removes citations that do not exist.
- **Hard limits** per incident: 12 steps, 400,000 tokens, $2 and 3 minutes (45 minutes with Ollama). Reaching one gives a partial report, not a crash.
- **Missing data is reported.** If a database stops, the report lists what could not be checked.

## Results

**There are no real LLM results yet.** Run `make eval` to produce them.

`scenarios/` has 55 incidents. 50 are **simulated** (`syn-`), made by `evals/synthetic.py`. 5 are **recorded** (`otel-`): a failure was caused on purpose in a running OpenTelemetry Demo shop and its real metrics, logs and traces were saved. Five are too few to measure real-world accuracy, so don't present these scores as that. Two simple rules without an LLM give the score to beat:

| Rule | Dev top-1 (40) | Holdout top-1 (15) |
|---|---|---|
| Blame the service in the alert | 32% (20% to 48%) | 7% (1% to 30%) |
| Blame the latest change | 22% (12% to 38%) | 20% (7% to 45%) |

Ranges are 95% confidence intervals.

`LLM_PROVIDER=offline` replaces the LLM with fixed rules for free tests. It scores 100% on the holdout set because the rules and the simulated scenarios have the same author. That shows the pipeline works and says **nothing** about accuracy.

## Run it

You need Docker with Compose v2 and `make`.

```bash
cp .env.example .env     # fill in OPENAI_API_KEY and the three passwords
make up                  # the first build takes several minutes
make seed
make doctor              # every line should say ok
make user NAME=asha      # your account; asks for a password
```

Open <http://localhost:8501>, sign in, choose an alert and select **Investigate**.

### Accounts

| Account | Can do | Created by |
|---|---|---|
| Yours | Read, add alerts, investigate, accept or reject reports | `make user NAME=asha` |
| `demo` | Read alerts and finished reports only | `DEMO_PASSWORD` in `.env`; visitors sign in with one click on **Use demo login** |

The API checks every request, not only the page. Every alert is saved with a number such as `AL-1001`. `make seed` adds the 55 in `scenarios/`.

### Pages

| Page | Shows |
|---|---|
| Dashboard | Totals, causes found, average time and cost |
| Alerts | Every alert, its reports, and a map of where the fault starts |
| Investigations | Every run with its answer, confidence and cost |
| Reviews | Reports waiting for a decision, and past decisions |
| Service map | What each service needs, and what breaks if it fails |
| Knowledge | Runbooks and past incidents |
| Audit trail | Who changed something, and when, without IP addresses |

### Choose the model

Set `LLM_PROVIDER` in `.env`, then run `make up` again.

| `LLM_PROVIDER` | Model | Cost | Needs |
|---|---|---|---|
| `openai` (in `.env.example`) | `gpt-6-luna` | Paid | `OPENAI_API_KEY` |
| `anthropic` | `claude-opus-5-6` | Paid | `ANTHROPIC_API_KEY` |
| `ollama` | Qwen, on your own machine | Free | About 5 GB more memory |
| `openai_compatible` | Any model on a hosted service, such as OpenRouter | Depends on the service | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` and prices |
| `offline` | Fixed rules, for testing only | Free | Nothing |

Use `LLM_MODEL` for another model, for example `gpt-6.1-terra` or `gpt-6.2-sol`.

**Embeddings** turn logs and runbooks into vectors for search. `EMBEDDING_PROVIDER=openai` uses `text-embedding-3-small` with the same key. `fastembed` runs a small model on your machine for free. Vectors of different models can't be mixed, so run `make up` and `make seed` again after a change.

**Qwen on Ollama**

- `make up` downloads the default, `qwen3:4b-instruct` (2.5 GB). To change it, set `LLM_MODEL` and run `make up`. With a GPU, `qwen3.5:9b` is a stronger choice.
- **Without a GPU, expect many minutes per investigation.** The time limit is 45 minutes instead of 3. The four specialists wait in line, because they share one processor.
- Small models make more mistakes than large ones. Measure it with `make eval ARGS="--setup multi --limit 5"`.
- If you use your own Ollama, start it with `OLLAMA_CONTEXT_LENGTH=16384`. The default of 4096 cuts off our prompts without an error. `make doctor` checks this.

**Claude**

Claude Opus 5.6 needs 30-day data retention on your Anthropic organization. If Claude declines a request for safety reasons, the API retries it on another Claude model. Set `LLM_FALLBACKS=false` to turn that off.

### API

| Request | Purpose |
|---|---|
| `POST /login`, `/logout` | Send the returned token as `Authorization: Bearer ...` |
| `GET /alerts`, `/alerts/{id}` | All alerts, or one with its investigations |
| `POST /alerts` | Save a new alert |
| `POST /incidents` | Investigate with `{"alert_id": "AL-1001"}` |
| `GET /incidents` | All investigations |
| `GET /incidents/{id}` | Status and report |
| `GET /incidents/{id}/stream` | Live progress as server-sent events |
| `POST /incidents/{id}/review` | `{"decision": "accept", "reason": "..."}` |
| `GET /topology` | Services and what they need |
| `GET /knowledge?query=memory` | Free keyword search in runbooks, or past incidents with `kind=incidents` |
| `GET /audit` | Who changed something, and when |
| `GET /health` | Database status, no sign-in needed |

Accepted answers become past incidents that later investigations can find.

### Use the tools from another MCP client

```bash
uv run python -m copilot.tools.server topology --scenario syn-019
```

## Deploy on Google Cloud

One Compute Engine VM runs both the demo and RootSleuth.

**1. Create the VM.** With OpenAI models, `e2-standard-4` (4 CPUs, 16 GB) fits everything:

| Part | Memory at most |
|---|---|
| Demo shop, the sum of its container limits | 8.1 GB |
| RootSleuth | 4 GB |
| Linux and Docker | about 1 GB |
| **Total** | **about 13 GB** |

Without the demo shop, `e2-standard-2` (8 GB) is enough. To run Qwen on the same VM as the demo, use `e2-standard-8` (32 GB). A VM costs money while it runs.

```bash
gcloud compute instances create rootsleuth --zone=us-central1-a --machine-type=e2-standard-4 \
  --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=60GB
gcloud compute ssh rootsleuth --zone=us-central1-a
```

**2. On the VM, install Docker** and log in again so the group change applies.

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo apt-get install -y git make tmux && sudo usermod -aG docker $USER && exit
```

**3. Start RootSleuth.**

```bash
git clone https://github.com/brsah/RootSleuth.git && cd RootSleuth
cp .env.example .env && nano .env    # use `openssl rand -hex 16` for each password
make up && make seed && make doctor
```

**4. Open it from your computer** through a tunnel, then go to <http://localhost:8501>.

```bash
gcloud compute ssh rootsleuth --zone=us-central1-a -- -L 8501:localhost:8501 -L 8000:localhost:8000
```

> **Do not open ports 8000 or 8501 in the firewall.** They have no encryption, so passwords could be read on the way. All ports listen on localhost only.

**5. Put the web page online** (optional).

1. Reserve a fixed IP address for the VM, and allow HTTP and HTTPS in the firewall.
2. Create a free name at [duckdns.org](https://www.duckdns.org) that points to this address.
3. Set `DEMO_DOMAIN` in `.env`, for example `DEMO_DOMAIN=rootsleuth.duckdns.org`, and run `make up`.

[Caddy](https://caddyserver.com) then serves the page with HTTPS. Only the web page is public, and it needs a sign-in. Visitors can use the read-only `demo` account if you set `DEMO_PASSWORD`, so they can't spend your API credits. To go back, empty `DEMO_DOMAIN` and run `make up` again.

**6. Connect the live demo** (optional).

```bash
git clone --branch 3.2.0 --depth 1 https://github.com/open-telemetry/opentelemetry-demo.git ~/opentelemetry-demo
echo 'DEMO_VERSION=3.2.0' >> ~/opentelemetry-demo/.env.override     # not the newest images
cp ~/RootSleuth/deploy/faults/compose.extras.yaml ~/opentelemetry-demo/   # roomier memory limits
(cd ~/opentelemetry-demo && make start)     # run it again if Kafka was too slow the first time
cd ~/RootSleuth && make up-live && make doctor-live
python3 -m deploy.faults.inject start payment-release     # break something
python3 -m deploy.faults.inject stop                      # repair it
```

About 8 minutes after breaking something, sign in and add an alert with **Alerts → New alert**, then choose **Investigate**. The baseline needs about 70 minutes of normal traffic first.

Stop the VM when you're done: `gcloud compute instances stop rootsleuth --zone=us-central1-a`.

### Record real scenarios

```bash
python3 -m deploy.faults.record otel-001 payment-release --split dev
```

One recording takes about 70 minutes, mostly quiet baseline. For many, write `id,recipe,split` lines to a file and run `--plan plan.csv` inside `tmux`. Each recording is checked for text that gives away the answer.

## Evaluate

```bash
make eval ARGS="--setup multi --limit 5"      # start small: paid models show an estimate first
make eval ARGS="--split all --repeat 3"       # final comparison: 600 investigations
```

It compares vector only, graph only, a single agent and the team on the same scenarios. Results are saved in `evals/results/`. A separate LLM judge checks whether the cited evidence supports each claim. To check the judge, label at least 50 claims by hand:

```bash
uv run python -m evals.labels export evals/results/RUN.json labels.csv   # then fill in the label column
uv run python -m evals.labels score labels.csv
```

An evaluation resets `past_incidents` to the hand-written set, so accepted incidents disappear from search. Their reviews are kept.

## Develop

```bash
make install
make check test
make test-integration    # needs throwaway databases, see CLAUDE.md
```

`SPEC.md` is the design and `CLAUDE.md` has the project rules.

## Known limits

- Simulated scenarios are cleaner than real incidents. Expect lower scores on recorded ones.
- Bad releases in recorded scenarios are simulated: a restart, a built-in failure flag and a change record.
- Neo4j Community has no user roles, so its tools are read-only through read-mode sessions. PostgreSQL tools use a separate read-only account.
- Instructions hidden in logs are treated as data by the prompts and the tool design, but no LLM is fully immune. The tools can only read, which limits the damage.
- The live time window ends 5 minutes after the alert, so an investigation started right away sees less data.
- One API process, no login and no automatic alert intake. See `SPEC.md` section 11 for what production would need.
