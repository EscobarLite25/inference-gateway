# Live monitoring (Prometheus + Grafana)

`docs/results.md` and `make dashboard` show results after a run. This setup shows the gateway and its replicas while they run.

```bash
make monitor        # starts Prometheus and Grafana in Docker
make gateway        # or: make experiment CFG=...  (anything on the usual ports)
open http://localhost:3300     # Grafana, dashboard "Agent gateway", no login
make monitor-down   # stop; Prometheus keeps 7 days of data in a Docker volume
```

## What it watches

| Prometheus job | Targets | Set in |
|---|---|---|
| `gateway` | `localhost:9400` | `deploy/monitoring/prometheus.yml` |
| `replicas` | fake replicas on 8100–8103 and vLLM on 8000–8001 | `deploy/monitoring/targets/replicas.json` (re-read every 10 s) |

Targets that are not running show as down; that is harmless. Data is scraped every 2 s.

## The dashboard

| Row | Panels | What to look for |
|---|---|---|
| Overview | policy, requests/s, active sessions, cache hit, healthy replicas, errors/s | |
| Load on each replica | in flight, predicted reading time queued, KV cache usage, vLLM running / waiting / preemptions | One replica much busier than the rest; memory reaching 100% |
| Cache | hit rate per replica, tokens read again/s, evictions and cache breaks/s | Hit rate dropping together with evictions rising: the eviction cascade |
| Routing decisions | new / home / move per second, moves by reason, requests held by continue-first | |
| Latency | first byte p50/p95 per replica, wait at the gateway p95, vLLM TTFT p95 | |

Each panel's (i) icon says what it shows.

- **Changing a panel:** edit `deploy/monitoring/build_dashboard.py`, run `python3 deploy/monitoring/build_dashboard.py`, then reload Grafana (it re-reads the file).
- **Saving changes made in the Grafana UI:** export the dashboard as JSON into `deploy/monitoring/grafana/dashboards/`.
- **Fake replicas run 4× faster than real time** (`time_scale` 0.25), so their times are 4× shorter than the replay's simulated seconds.

## Using it on a GPU machine

The same `docker compose` file works on Linux, where `host.docker.internal` is mapped to the host. Edit `targets/replicas.json` to list the vLLM servers' ports.

Kaggle notebooks cannot run Docker. There, the experiment results (and `make dashboard`) are the record.
