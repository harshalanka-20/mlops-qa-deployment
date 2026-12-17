"""Live HTTP service-contract smoke test. Defaults to deterministic fixture mode."""
import argparse
import httpx

from backend.fixtures import EXAMPLES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:9044")
    p.add_argument("--mode",choices=("fixture","local","api"),default="fixture")
    args = p.parse_args()
    with httpx.Client(base_url=args.url,timeout=180,trust_env=False) as client:
        health = client.get("/health")
        health.raise_for_status()
        assert health.json()["mode"] == args.mode, health.json()
        print("Health:", health.json())
        c,q,expected = EXAMPLES[0]
        response = client.post("/qa",json={"context":c,"question":q})
        response.raise_for_status()
        data = response.json()
        assert data["mode"] == args.mode, data
        assert data["status"] == "answered", data
        assert data["answer"] == expected, data
        assert c[data["start"]:data["end"]] == expected, data
        print("Answer contract verified:", data)
        invalid = client.post("/qa",json={"context":"","question":q})
        assert invalid.status_code == 422
        ready = client.get("/ready")
        ready.raise_for_status()
        metrics = client.get("/metrics")
        metrics.raise_for_status()
        assert "qa_requests_total" in metrics.text
        print("Validation, readiness and metrics verified")


if __name__ == "__main__":
    main()
