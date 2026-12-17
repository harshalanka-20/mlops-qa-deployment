"""Gradio client for the separate FastAPI service."""
import json
import os
from time import perf_counter

import httpx

from backend.fixtures import EXAMPLES

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:9044").rstrip("/")


def ask(context, question):
    if not context.strip() or not question.strip():
        return "", "Enter both a passage and a question."
    t0 = perf_counter()
    try:
        with httpx.Client(timeout=180, trust_env=False) as client:
            response = client.post(BACKEND_URL + "/qa",
                                   json={"context":context,"question":question})
            response.raise_for_status()
            result = response.json()
        if not isinstance(result, dict) or result.get("status") not in ("answered","no_answer"):
            return "", "Unexpected response format."
        span = (f'characters {result["start"]}–{result["end"]}'
                if result.get("start") is not None else "none")
        score = result.get("score")
        info = (f'Mode: {result["mode"]} | Model: {result["model"]} | '
                f'Backend: {result["latency_ms"]:.1f} ms | UI round trip: '
                f'{(perf_counter()-t0)*1000:.1f} ms | Span: {span}')
        if score is not None:
            info += f" | Provider score: {score:.3f} (not calibrated)"
        answer = result["answer"] or "No answer found in the passage."
        if result["mode"] == "fixture":
            info += " | Deterministic fixture (only predefined examples supported)"
        return answer, info
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail")
            detail = detail if isinstance(detail,str) else "Invalid request"
        except (ValueError, AttributeError):
            detail = "Request failed"
        return "", f"HTTP {exc.response.status_code}: {detail}"
    except (httpx.RequestError, ValueError, KeyError, TypeError):
        return "", "Backend unavailable or invalid response. Verify the server and retry."


def status():
    try:
        with httpx.Client(timeout=5, trust_env=False) as client:
            response = client.get(BACKEND_URL + "/health")
            response.raise_for_status()
            return json.dumps(response.json(), indent=2)
    except (httpx.HTTPError, ValueError):
        return "Backend unavailable."


def build_ui():
    import gradio as gr
    with gr.Blocks(title="Question Answering Service") as demo:
        gr.Markdown("# Question answering service\nExtract an answer from the supplied passage using the configured backend.")
        with gr.Row():
            with gr.Column(scale=3):
                context = gr.Textbox(label="Passage", lines=7, value=EXAMPLES[0][0])
                question = gr.Textbox(label="Question", value=EXAMPLES[0][1])
                submit = gr.Button("Get answer", variant="primary")
            with gr.Column(scale=2):
                answer = gr.Textbox(label="Extracted answer", lines=3, interactive=False)
                meta = gr.Textbox(label="Run details", lines=4, interactive=False)
                check = gr.Button("Check service status")
                health = gr.Textbox(label="Backend health", lines=4, interactive=False)
        gr.Examples(examples=[[c,q] for c,q,_ in EXAMPLES], inputs=[context,question])
        submit.click(ask,[context,question],[answer,meta])
        question.submit(ask,[context,question],[answer,meta])
        check.click(status,outputs=health)
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name=os.getenv("FRONTEND_HOST","127.0.0.1"),
                      server_port=int(os.getenv("FRONTEND_PORT","7044")),
                      share=False)
