# MLOps Question Answering Service

Portable adaptation of a WPI MLOps case study comparing local model inference and hosted inference. A Gradio frontend sends passages and questions to a separate FastAPI backend. Both model engines use the same extractive question-answering contract.

```mermaid
flowchart LR
    User --> UI["Gradio frontend"]
    UI --> API["FastAPI /qa"]
    API --> V["Validation and engine selection"]
    V --> F["Deterministic smoke-test fixtures"]
    V --> L["Local BERT / Transformers"]
    V --> H["Hugging Face hosted QA"]
    API --> T["Health, readiness, metrics"]
```

## Deployment modes

| Mode | Purpose | Requirements |
| --- | --- | --- |
| `fixture` | Offline service smoke test with four predefined examples | Basic Python dependencies |
| `local` | Extractive question answering with the original BERT model | PyTorch, Transformers, first-use model download |
| `api` | Hosted question answering | Hugging Face token and accessible QA model |

The original case study used separate deployments on port pairs 7044/9044 (local) and 7004/9004 (hosted). This portfolio adaptation unifies them under configurable services. Container deployment, CI, explicit input validation, readiness, telemetry, and the fixture engine are new additions.

## Run locally (Windows PowerShell, Python 3.11)

From the repository root:

```powershell
python -m pip install -r requirements.txt -r requirements-frontend.txt
python -m unittest discover -s tests -v
```

**Terminal 1 — backend (offline smoke test)**

```powershell
$env:QA_MODE = "fixture"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 9044
```

**Terminal 2 — frontend**

```powershell
$env:BACKEND_URL = "http://127.0.0.1:9044"
python -m frontend.app
```

Visit http://127.0.0.1:7044 and click **Get answer**. The predefined passage asks what provides the user interface; the fixture returns **Gradio**. Unknown questions return no answer in fixture mode, which is a deterministic service test and has no learned model.

Swagger UI is at http://127.0.0.1:9044/docs.

**Terminal 3 — service verification**

```powershell
python -m scripts.smoke_test --mode fixture
python -m scripts.benchmark --repeats 10
```

The benchmark measures sequential request latency for the selected backend and reports first-request timing separately. It is not an accuracy evaluation or load test.

## Real local inference

Stop Terminal 1 with Ctrl+C, install the model dependencies, and restart:

```powershell
python -m pip install -r requirements-local.txt
$env:QA_MODE = "local"
$env:QA_DEVICE = "auto"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 9044
```

The service loads [deepset/bert-base-uncased-squad2](https://huggingface.co/deepset/bert-base-uncased-squad2) on the first QA request. CUDA is selected when available; otherwise it uses CPU. Model weights are downloaded from the model publisher and are not bundled. The classifier uses the AutoTokenizer / AutoModelForQuestionAnswering APIs rather than the older QA pipeline interface, with overlapping context windows and a SQuAD2-style null-answer decision. No local confidence calibration is claimed.

From Terminal 3:

```powershell
python -m scripts.smoke_test --mode local
python -m scripts.benchmark --repeats 10
```

Try additional passages in the UI after the first request succeeds. Use only non-sensitive example text.

## Hosted inference

Install the hosted client, set `HF_TOKEN` privately in the backend environment, then start a backend with `QA_MODE=api`. A hosted request transmits the passage and question to Hugging Face; never enter private documents in this mode.

```powershell
python -m pip install -r requirements-api.txt
$env:QA_MODE = "api"
# Set HF_TOKEN locally before launching. Do not commit it or paste it into chat.
$env:QA_API_MODEL = "deepset/bert-base-uncased-squad2"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 9004
```

Start the frontend in another terminal with `BACKEND_URL=http://127.0.0.1:9004` and `FRONTEND_PORT=7004` set as environment variables. The default remote model matches the original study, but current provider availability and account access may vary. Use a provider-supported extractive QA model via `QA_API_MODEL` if necessary; comparisons with different checkpoints are not controlled model comparisons. The API returns a sanitized error when the provider is unavailable. Real hosted access is optional.

```powershell
python -m scripts.smoke_test --mode api --url http://127.0.0.1:9004
```

## Operations

| Endpoint | Meaning |
| --- | --- |
| `GET /health` | Process liveness and selected engine |
| `GET /ready` | Fixture ready; local model warm; hosted token configured (not a remote availability check) |
| `POST /qa` | Typed question and passage; exact answer span, mode, latency, optional provider score |
| `GET /metrics` | Per-process Prometheus-format request counters and duration sum/count |
| `GET /docs` | OpenAPI docs and interactive API testing |

Input constraints reject blank or oversized inputs. Inference failures return non-2xx responses without disclosing upstream response bodies, input text, or credentials. Local readiness returns HTTP 503 while cold and becomes ready after model loading. Process logs are structured and exclude question/passage text. Metrics reset when the process restarts and are per worker.

### Docker Compose

With Docker and Compose installed:

```powershell
docker compose up --build -d
docker compose ps
docker compose logs --tail 30 backend frontend
python -m scripts.smoke_test --mode fixture
docker compose down
```

Default Compose uses the lightweight fixture backend with a liveness healthcheck, two distinct containers, and restart-on-exit policies. Host bindings are loopback-only. For CPU local inference in Docker set `INSTALL_LOCAL=1` and `QA_MODE=local` before building; this installs larger model dependencies and uses a named cache volume. For the API mode supply the token through an ignored `.env` file or your local environment. See [deployment notes](docs/deployment.md).

## Testing and CI

Twenty-two automated unit and service-contract tests cover response validation, exact context spans, cold/configured readiness, telemetry, error-message sanitation, and typed/mapping hosted responses. GitHub Actions is configured to run the tests and an offline live HTTP smoke test, then build and start the two Docker Compose services in a separate job, check the frontend HTTP endpoint, and invoke the real frontend callback against the fixture backend. The Docker workflow must run on GitHub before container success can be claimed. The fixture test and mocked engine tests do not establish learned-model accuracy, hosted availability, or production performance. The actual local BERT model passed the owner-run service smoke test. Hosted inference was tested with a mocked Hugging Face client; live provider access remains unverified because no token is configured.

## Attribution and limitations

Academic team case-study adaptation. The original BERT checkpoint is published by deepset under CC BY 4.0; see the [model card](https://huggingface.co/deepset/bert-base-uncased-squad2) and [license](https://creativecommons.org/licenses/by/4.0/). No checkpoint or course-provided private materials are distributed. Hosted scores and the local null-span heuristic are not calibrated. This is a development deployment, without public authentication, distributed monitoring, or a production service-level guarantee.

## Local deployment benchmark

Measured on an ASUS TUF laptop (RTX 4060 available; exact selected inference device was not logged). Model: deepset/bert-base-uncased-squad2. Test date: December 17, 2026. Ten sequential requests with an already warmed model, excluding the benchmark's initial warm-up request.

| Metric | Observed result |
| --- | ---: |
| Median HTTP latency | 15.055 ms |
| P95 HTTP latency | 33.17 ms |
| Median backend latency | 12.765 ms |
| Answered requests | 10/10 |

The actual BERT service smoke test verified the expected answer "Gradio", exact span offsets, readiness after model initialization, input validation and metrics. This small repeated-query benchmark is a local performance observation, not an accuracy evaluation, concurrent load test or production SLO. The hosted backend is optional and its real endpoint has not yet been tested.
