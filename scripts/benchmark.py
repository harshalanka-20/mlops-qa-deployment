"""Sequential latency measurement for a running QA service; no external evaluation metric."""
import argparse
import json
import math
from statistics import median
from time import perf_counter

import httpx

from backend.fixtures import EXAMPLES


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:9044")
    p.add_argument("--repeats",type=int,default=10)
    args=p.parse_args()
    if not 1 <= args.repeats <= 100:
        p.error("--repeats must be 1-100")
    c,q,_=EXAMPLES[0]
    with httpx.Client(base_url=args.url,timeout=180,trust_env=False) as client:
        health=client.get("/health")
        health.raise_for_status()
        print("Service:",health.json())
        def run():
            before=perf_counter()
            r=client.post("/qa",json={"context":c,"question":q})
            r.raise_for_status()
            data=r.json()
            return round((perf_counter()-before)*1000,2),data["latency_ms"],data["status"]
        warmup=run()
        runs=[run() for _ in range(args.repeats)]
    latencies=sorted(x[0] for x in runs)
    report={"mode":health.json()["mode"],"model":health.json()["model"],
            "first_request_http_ms":warmup[0],"measured_requests":args.repeats,
            "median_http_ms":median(latencies),
            "p95_http_ms":latencies[math.ceil(.95*len(latencies))-1],
            "median_backend_ms":median(x[1] for x in runs),
            "answered":sum(x[2]=="answered" for x in runs)}
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
