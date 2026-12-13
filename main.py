"""Generate the required campaign plans from the supplied December dataset."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from agent import CampaignAgent


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the December campaign allocation agent.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Challenge checkout root.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path (default: root/output.csv).")
    parser.add_argument("--sample", action="store_true", help="Run the 37 sample requests instead of the 500 scored requests.")
    args = parser.parse_args()

    root = args.root.resolve()
    agent = CampaignAgent(root)
    requests = agent.data.sample_requests if args.sample else agent.data.requests
    rows, traces = agent.run(requests)

    output_path = (args.output or (root / ("sample_output_generated.csv" if args.sample else "output.csv"))).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=OUTPUT_COLUMNS, lineterminator="\n",
            extrasaction="ignore", quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in OUTPUT_COLUMNS})

    trace_path = HERE / "traces" / ("sample_agent_traces.jsonl" if args.sample else "scored_agent_traces.jsonl")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8", newline="\n") as handle:
        for trace in traces:
            handle.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")

    allocated = sum(
        sum(item["allocation_usd"] for item in json.loads(row["allocations_json"]))
        for row in rows
    )
    print(f"Generated {len(rows)} plans: {output_path}")
    print(f"Agent trace: {trace_path}")
    print(f"Total rollout allocation: ${allocated:,.2f}")
    print(f"Rows with at least one allocation: {sum(bool(json.loads(r['allocations_json'])) for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
