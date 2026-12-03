"""Measure the existing PDF API before changing library storage.

Run against an already-started local server. No model or server changes.
"""
import argparse
import json
import math
import statistics
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen


CASES = (
    ("all_semantic", "semantic", None),
    ("all_hybrid", "hybrid", None),
    ("bert_semantic", "semantic", ["BERT"]),
    ("bert_hybrid", "hybrid", ["BERT"]),
)


def validate_response(response, titles=None):
    if not isinstance(response, dict) or not isinstance(response.get("answer"), str):
        raise ValueError("Missing answer string")
    for key in ("citations", "evidence_used"):
        if not isinstance(response.get(key), list):
            raise ValueError(f"Missing {key} array")
    accepted = response["evidence_used"]
    citations = response["citations"]
    if not accepted and citations:
        raise ValueError("Citations exist without accepted evidence")
    def source_key(row):
        return (row["paper_title"], row["page_number"], row["chunk_id"])
    keys = {source_key(row) for row in accepted}
    if any(source_key(row) not in keys for row in citations):
        raise ValueError("Citation does not match an accepted chunk")
    for row in accepted + citations + response.get("retrieved_candidates", []):
        if titles is not None and row["paper_title"] not in titles:
            raise ValueError("Paper scope violated")
    return {"accepted_chunks": len(accepted), "citations": len(citations)}


def summarize(rows):
    successes = [r["seconds"] for r in rows if r["ok"]]
    ordered = sorted(successes)
    return {
        "requests": len(rows),
        "successful": len(successes),
        "failed": len(rows) - len(successes),
        "median_seconds": statistics.median(ordered) if ordered else None,
        "p95_seconds_nearest_rank": ordered[math.ceil(.95 * len(ordered)) - 1] if ordered else None,
    }


def request_json(base, path, payload=None, timeout=300):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(base.rstrip("/") + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def run(base, repeats, timeout):
    health = request_json(base, "/api/health", timeout=timeout)
    papers = request_json(base, "/api/papers", timeout=timeout)["papers"]
    if "BERT" not in papers:
        raise ValueError("Baseline needs the original BERT sample paper")
    rows = []
    # First encounter of a case is kept separate from repeated requests.
    # These are not process cold starts: the server is already running.
    for iteration in range(repeats + 1):
        for name, mode, titles in CASES:
            payload = {"question": "What is masked language modeling?", "search_mode": mode}
            if titles is not None:
                payload["paper_titles"] = titles
            start = time.perf_counter()
            row = {"case": name, "iteration": iteration, "phase": "first" if iteration == 0 else "repeat"}
            try:
                response = request_json(base, "/api/search", payload, timeout)
                row.update(validate_response(response, titles), ok=True)
            except Exception as error:
                row.update(ok=False, error=f"{type(error).__name__}: {error}")
            row["seconds"] = round(time.perf_counter() - start, 6)
            rows.append(row)
            print(f"{name:15} {row['phase']:6} {row['seconds']:8.3f}s {'PASS' if row['ok'] else row['error']}")
    summaries = {name: summarize([r for r in rows if r["case"] == name and r["phase"] == "repeat"]) for name, _, _ in CASES}
    return {"health": health, "papers": papers, "repeat_count": repeats, "rows": rows, "repeat_summary": summaries,
            "notes": "Client-observed latency; server was already running. Structural checks do not measure answer relevance. Small-sample p95 is descriptive only."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", type=Path, default=Path("reports/application_baseline.json"))
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("repeats and timeout must be positive")
    report = run(args.base_url, args.repeats, args.timeout)
    report["client_git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    report["client_tracked_worktree_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip())
    report["notes"] += " Client Git state is not proof of the server's source version; restart server from the same checkout."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")
    return int(any(not row["ok"] for row in report["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
