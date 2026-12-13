# Campaign Budget Allocation Agent

A deterministic, evidence-first agent for the HackerRank Orchestrate December 2026 challenge, **“Are the Campaigns Working?”**

The solution reads the supplied CSV files, eight SQLite databases, campaign briefs, image/video catalog, and request cutoffs. It produces one budget plan for each of the 500 scored requests in the exact root `output.csv` schema.

## Run

From the repository root:

```bash
python code/main.py
```

Generate the 37 worked examples for local comparison:

```bash
python code/main.py --sample
```

Run the evaluator after generating the scored output:

```bash
python code/evaluation/main.py
```

The scored run writes:

- `output.csv`
- `code/traces/scored_agent_traces.jsonl`

The sample run writes:

- `sample_output_generated.csv`
- `code/traces/sample_agent_traces.jsonl`

The evaluator writes `code/evaluation/evaluation.md`.

## Architecture

- `agent.py`
  - `CampaignData` loads CSVs, briefs, media metadata, and all eight SQLite databases.
  - `CampaignAgent` builds case-scoped candidates, applies eligibility and as-of filters, calculates primary and secondary metrics, evaluates signed creative/placement constraints, allocates rollout budgets, analyzes completed A/B tests, and drafts proposed tests.
  - The optimizer respects campaign identity, eligible scopes, scope caps, ad-level caps, shared caps, secondary-metric limits, additional safety checks, and indivisible signed bookings.
  - Every output decision includes evidence references and a concise rationale.
- `tools.py`
  - Shared database, metric, timestamp, media-window, and parsing helpers.
- `evaluation/main.py`
  - Validates the exact output schema, 500-case coverage, JSON shape, budget reconciliation, scope/ad/shared caps, eligibility, primary/secondary evidence, creative approvals, dated evidence, fixed bookings, A/B caveats, and timed test feasibility.
  - Re-runs the 37 sample cases and compares allocations, unallocated budget, decision metrics, creative recommendations, and comparisons against the provided worked output.
- `traces/scored_agent_traces.jsonl`
  - One machine-readable trace per scored request, including candidate decisions, selected evidence, allocation steps, comparisons, and rationale inputs.

## Evidence and decision rules

1. **As-of discipline:** deliveries, outcome reports, secondary reports, ad limits, A/B records, and video-segment reports are filtered to the request's `as_of` date. Future evidence is not used to justify current spend.
2. **Scope and campaign eligibility:** `case_id` maps to case scopes; deliveries are joined to campaign ads only when the campaign ID matches and the scope is eligible.
3. **Primary objective:** candidates are ranked according to the request's objective (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`). Signed contribution terms are used for net-value requests where supplied.
4. **Secondary constraints:** a candidate is funded only when the latest as-of secondary metric satisfies the request's operator and limit. Pending or unavailable evidence is not treated as a pass.
5. **Creative and placement clearance:** current signed handoff/limit notes are checked against the actual image/video asset and, for video, the served playback window. A source video is not assumed to be compliant merely because another cut from the same file was approved.
6. **Budget controls:** scope caps, ad caps, shared caps, and fixed booking quotes are applied before spend is assigned. Unsupported budget remains unallocated.
7. **A/B analysis:** arms are pooled only when assignment/roster evidence supports mutually exclusive cohorts. If assignment evidence is invalid, the result is caveated and no causal creative lift is claimed. Served windows, CTAs, assets, and copy differences are reported separately.
8. **Test planning:** proposed test costs are separate from rollout allocations. When a dated readout is requested, the agent adds full delivery days and full review days from the stated start date (start date is day zero).

## Dependencies and model usage

The implementation uses Python's standard library and the supplied local challenge data. No external service, API key, hosted LLM, or VLM is required or called by this implementation. Creative/placement checks are deterministic rules tied to the supplied handoff notes, asset paths, and video-segment evidence. `requirements.txt` is intentionally empty.

## Output

The root `output.csv` has exactly these columns:

`case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`

JSON fields are compact, single-line arrays. Empty arrays are `[]`; pending or undefined measurements remain `null` with an explicit status rather than being converted to zero.
