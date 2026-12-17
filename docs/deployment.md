# Deployment and operations

## Original case study and portfolio changes

The original applications used one FastAPI backend and one Gradio frontend for each inference variant. Both used the same SQuAD2-fine-tuned BERT model identifier. They had basic liveness endpoints and displayed inference/UI latency; the course exercise deployed the local and hosted variants separately. Source-level evidence covers those applications. The original VM supervision/watchdog configuration and uptime records are not included in this repository.

This adaptation provides one API contract, configurable inference engines, offline contract fixtures, explicit readiness, sanitized errors, request metrics, Docker Compose topology, and a CI workflow. These are new engineering additions. No historical uptime, accuracy, throughput, or latency numbers are fabricated.

## Diagnostic checklist

1. Check `/health` on the backend port. If unreachable, start the backend and inspect process logs.
2. Check `/ready`. A local cold state is expected before the first question triggers model loading; a missing API token produces not-configured status.
3. Submit the predefined example to `/qa` through the UI or smoke test. First local invocation may download weights.
4. Inspect `/metrics` after successful and failed requests. Metrics do not count schema-invalid requests rejected before reaching the route. The duration summary exposes count and sum, not percentile estimates; the benchmark computes client-side percentiles.
5. Check frontend `BACKEND_URL` if the backend works but the UI cannot connect.

## Resilience and scope

The Compose liveness check verifies that the backend responds. `restart: unless-stopped` restarts a container whose main process exits; it does not automatically repair an unhealthy running process. The frontend waits for backend liveness during startup. The local model warms lazily; simultaneous first requests are serialized. No automatic switching to a different model or synthetic answers occurs when real inference fails. Use one backend worker for the local model to avoid duplicating weights.

For public deployment add authentication, TLS, resource limits, rate limiting, a monitoring collector and appropriate secret management. Do not expose the development endpoints or send confidential passages to a hosted inference service. No original VM credentials or host addresses are needed for these instructions.
