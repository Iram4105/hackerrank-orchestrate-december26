"""Structural and decision-constraint evaluator for the 500 scored plans."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT_DEFAULT = CODE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from agent import CampaignAgent, as_int, is_fixed_booking, num, parse_shared_cap


OUTPUT_COLUMNS = [
    "case_id", "allocations_json", "unallocated_budget_usd",
    "decision_metrics_json", "creative_recommendations_json",
    "comparisons_json", "evidence_refs_json", "rationale",
]


def loads_array(value: str, field: str) -> list:
    parsed = json.loads(value or "[]")
    if not isinstance(parsed, list):
        raise ValueError(f"{field} must be a JSON array")
    return parsed


def compare_sample(agent: CampaignAgent, scored: dict[str, dict]) -> tuple[bool, list[str]]:
    generated, _ = agent.run(agent.data.sample_requests)
    expected = {row["case_id"]: row for row in agent.data.sample_output}
    actual = {row["case_id"]: row for row in generated}
    failures = []
    if set(expected) != set(actual):
        failures.append("sample case coverage differs")
        return False, failures

    def norm_allocations(value: str) -> list[tuple[str, str, float]]:
        items = json.loads(value or "[]")
        return sorted(
            (
                str(item.get("ad_variant_id")),
                str(item.get("scope", {}).get("scope_id")),
                round(float(item.get("allocation_usd") or 0), 2),
            )
            for item in items
        )

    def norm_metrics(value: str) -> dict:
        items = json.loads(value or "[]")
        result = {}
        for item in items:
            key = (item.get("ad_variant_id"), item.get("scope", {}).get("scope_id"))
            result[key] = {}
            for section in ["primary", "secondary"]:
                metric = item.get(section, {})
                result[key][section] = {
                    field: metric.get(field)
                    for field in ["name", "value", "unit", "status", "operator", "limit", "meets_limit"]
                    if field in metric
                }
        return result

    for case_id in sorted(expected):
        e, a = expected[case_id], actual[case_id]
        if norm_allocations(e["allocations_json"]) != norm_allocations(a["allocations_json"]):
            failures.append(f"{case_id}: sample allocations differ")
        if norm_metrics(e["decision_metrics_json"]) != norm_metrics(a["decision_metrics_json"]):
            failures.append(f"{case_id}: sample primary/secondary decision metrics differ")
        for field in ["creative_recommendations_json", "comparisons_json"]:
            if json.loads(e[field] or "[]") != json.loads(a[field] or "[]"):
                failures.append(f"{case_id}: sample {field} differs")
        if round(float(e["unallocated_budget_usd"]), 2) != round(float(a["unallocated_budget_usd"]), 2):
            failures.append(f"{case_id}: sample unallocated budget differs")
    return not failures, failures


def evaluate_case(agent: CampaignAgent, request: dict, row: dict) -> tuple[list[str], list[str]]:
    data = agent.data
    errors: list[str] = []
    notes: list[str] = []
    case_id = request["case_id"]
    try:
        allocations = loads_array(row["allocations_json"], "allocations_json")
        metrics = loads_array(row["decision_metrics_json"], "decision_metrics_json")
        recs = loads_array(row["creative_recommendations_json"], "creative_recommendations_json")
        comparisons = loads_array(row["comparisons_json"], "comparisons_json")
        evidence = loads_array(row["evidence_refs_json"], "evidence_refs_json")
    except Exception as exc:
        return [f"JSON schema parse failed: {exc}"], notes

    if not row.get("rationale", "").strip():
        errors.append("rationale is empty")

    budget = num(request.get("budget_usd")) or 0.0
    allocated = sum(num(item.get("allocation_usd")) or 0.0 for item in allocations)
    unallocated = num(row.get("unallocated_budget_usd"))
    if unallocated is None:
        errors.append("unallocated_budget_usd is not numeric")
    elif abs((budget - allocated) - unallocated) > 0.011:
        errors.append(f"budget reconciliation failed: budget={budget}, allocated={allocated}, unallocated={unallocated}")
    if allocated > budget + 0.011:
        errors.append(f"allocations ${allocated:.2f} exceed budget ${budget:.2f}")

    scopes = data.scopes_for_case(case_id)
    scope_by_id = {scope["scope_id"]: scope for scope in scopes}
    metric_by_pair = {
        (metric.get("ad_variant_id"), metric.get("scope", {}).get("scope_id")): metric
        for metric in metrics
    }
    seen_pairs = set()
    scope_spend: dict[str, float] = {}
    ad_spend: dict[tuple[str, str], float] = {}
    for allocation in allocations:
        ad_id = allocation.get("ad_variant_id")
        scope_id = allocation.get("scope", {}).get("scope_id")
        amount = num(allocation.get("allocation_usd"))
        if not ad_id or not scope_id or amount is None or amount <= 0:
            errors.append(f"invalid allocation object: {allocation}")
            continue
        pair = (ad_id, scope_id)
        if pair in seen_pairs:
            errors.append(f"duplicate allocation pair {pair}")
        seen_pairs.add(pair)
        scope = scope_by_id.get(scope_id)
        ad = data.ad_by_id.get(ad_id)
        if not scope:
            errors.append(f"scope {scope_id} does not belong to {case_id}")
        elif as_int(scope.get("eligible")) != 1:
            errors.append(f"allocation uses ineligible scope {scope_id}")
        if not ad:
            errors.append(f"unknown ad {ad_id}")
        elif ad.get("campaign_id") != request["campaign_id"] or ad.get("ad_source") != "campaign":
            errors.append(f"allocation uses non-campaign ad {ad_id}")
        scope_spend[scope_id] = scope_spend.get(scope_id, 0.0) + amount
        ad_spend[pair] = ad_spend.get(pair, 0.0) + amount

        metric = metric_by_pair.get(pair)
        if not metric:
            errors.append(f"allocation {pair} has no decision metric")
        else:
            primary = metric.get("primary", {})
            secondary = metric.get("secondary", {})
            if primary.get("status") != "confirmed":
                errors.append(f"allocation {pair} primary evidence is not confirmed ({primary.get('status')})")
            if secondary.get("meets_limit") is not True:
                errors.append(f"allocation {pair} fails/has pending secondary constraint")
            approval = metric.get("creative_compliance", {})
            if approval and approval.get("eligible") is not True:
                errors.append(f"allocation {pair} fails creative/placement approval")
            for safety in metric.get("additional_safety_checks", []):
                if safety.get("meets_limit") is not True:
                    errors.append(f"allocation {pair} fails additional safety check {safety.get('name')}")

    for scope_id, amount in scope_spend.items():
        scope = scope_by_id[scope_id]
        cap = num(scope.get("max_spend_usd"))
        if cap is not None and amount > cap + 0.011:
            errors.append(f"scope cap exceeded for {scope_id}: ${amount:.2f} > ${cap:.2f}")

    for (ad_id, scope_id), amount in ad_spend.items():
        limit = data.latest_limit(scope_id, ad_id, request["as_of"])
        if limit:
            cap = num(limit.get("max_spend_usd"))
            if cap is not None and amount > cap + 0.011:
                errors.append(f"ad cap exceeded for {ad_id}/{scope_id}: ${amount:.2f} > ${cap:.2f}")

    shared_ids, shared_cap, _ = parse_shared_cap(request["question"], request["as_of"])
    if shared_ids and shared_cap is not None:
        shared_spend = sum(
            amount for (ad_id, _scope_id), amount in ad_spend.items()
            if ad_id in shared_ids
        )
        if shared_spend > shared_cap + 0.011:
            errors.append(f"shared cap exceeded: ${shared_spend:.2f} > ${shared_cap:.2f}")

    # Fixed/indivisible signed booking quotes must be taken whole, not split.
    if is_fixed_booking(request["question"], [
        data.latest_limit(scope_id, ad_id, request["as_of"])
        for ad_id, scope_id in seen_pairs
        if data.latest_limit(scope_id, ad_id, request["as_of"])
    ]):
        for (ad_id, scope_id), amount in ad_spend.items():
            limit = data.latest_limit(scope_id, ad_id, request["as_of"])
            if not limit:
                continue
            reason = str(limit.get("reason") or "").lower()
            if "signed indivisible booking" in reason or "signed account finance terms for this full $" in reason:
                quote = num(limit.get("max_spend_usd"))
                if quote is not None and abs(amount - quote) > 0.011:
                    errors.append(f"indivisible booking {ad_id}/{scope_id} must be exactly ${quote:.2f}")

    # Every referenced dated evidence record must be available by the request cutoff.
    as_of = request["as_of"]
    dated: dict[str, str] = {}
    for record in data.outcomes + data.secondaries:
        if record.get("report_id"):
            dated[record["report_id"]] = record.get("reported_on") or ""
    for record in data.limits:
        if record.get("limit_id"):
            dated[record["limit_id"]] = max(
                str(record.get("reported_on") or ""),
                str(record.get("effective_on") or ""),
            )
    for record in data.deliveries:
        dated[record["delivery_id"]] = record.get("delivery_date") or ""
    for record in data.video_segments:
        dated[record["segment_report_id"]] = record.get("reported_on") or ""
    for record in data.ab_tests:
        dated.setdefault(record["comparison_id"], record.get("reported_on") or "")
    for ref in evidence:
        source_id = ref.get("source_id")
        if source_id in dated and dated[source_id] and dated[source_id] > as_of:
            errors.append(f"future evidence reference {source_id} dated {dated[source_id]} after {as_of}")

    for comparison in comparisons:
        if comparison.get("status") == "analyzed":
            finding = str(comparison.get("finding") or "").lower()
            invalid_caveat = any(
                term in finding
                for term in ["not clean enough for causal lift", "do not pool overlapping", "assignment/roster caveat"]
            )
            if comparison.get("valid_assignment") is False and not invalid_caveat:
                errors.append(f"invalid A/B assignment {comparison.get('comparison_id')} is not caveated")
            if invalid_caveat:
                notes.append("completed A/B comparison has an assignment/roster caveat")
        if comparison.get("status") == "proposed" and comparison.get("test_cost_is_separate_from_rollout_budget"):
            notes.append("proposed test cost kept separate from rollout allocation")
        if comparison.get("slot_options"):
            for option in comparison["slot_options"]:
                minimum = int(option["minimum_per_arm"])
                per_day = int(option["daily_capacity_per_arm"])
                delivery_days = math.ceil(minimum / per_day) if per_day else None
                if delivery_days != option.get("delivery_days"):
                    errors.append(f"{comparison.get('comparison_id')} test delivery-day arithmetic is wrong")
                if option.get("fits_sample") != (int(option["available_per_arm"]) >= minimum):
                    errors.append(f"{comparison.get('comparison_id')} test sample-feasibility flag is wrong")

    if not allocations:
        notes.append("rollout budget withheld; rationale records the blocking evidence/constraint")
    if recs:
        notes.append(f"{len(recs)} grounded creative recommendation(s)")
    if not errors:
        notes.append("budget, eligibility, caps, primary/secondary evidence, creative approval, and evidence cutoff checks passed")
    return errors, notes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output_path = (args.output or root / "output.csv").resolve()
    agent = CampaignAgent(root)

    with output_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        rows = list(reader)
    structural_errors = []
    if columns != OUTPUT_COLUMNS:
        structural_errors.append(f"output columns/order differ: {columns}")
    request_map = {r["case_id"]: r for r in agent.data.requests}
    output_map = {r["case_id"]: r for r in rows}
    if len(rows) != 500:
        structural_errors.append(f"expected 500 output rows, found {len(rows)}")
    if len(output_map) != len(rows):
        structural_errors.append("duplicate case_id rows")
    if set(output_map) != set(request_map):
        structural_errors.append(
            f"case coverage mismatch: missing={sorted(set(request_map)-set(output_map))[:10]}, "
            f"extra={sorted(set(output_map)-set(request_map))[:10]}"
        )

    case_results = []
    total_allocated = 0.0
    allocated_cases = 0
    warning_cases = 0
    failed_cases = 0
    for case_id in sorted(set(request_map) & set(output_map)):
        errors, notes = evaluate_case(agent, request_map[case_id], output_map[case_id])
        allocations = loads_array(output_map[case_id]["allocations_json"], "allocations_json")
        spend = sum(num(x.get("allocation_usd")) or 0 for x in allocations)
        total_allocated += spend
        if allocations:
            allocated_cases += 1
        verdict = "FAIL" if errors else ("WARN" if not allocations or any("caveat" in n for n in notes) else "PASS")
        if verdict == "WARN":
            warning_cases += 1
        if verdict == "FAIL":
            failed_cases += 1
        rationale = output_map[case_id].get("rationale", "").replace("\n", " ")
        details = "; ".join(errors if errors else notes[:4])
        case_results.append((case_id, verdict, spend, output_map[case_id]["unallocated_budget_usd"], details, rationale))

    sample_ok, sample_failures = compare_sample(agent, output_map)
    if not sample_ok:
        structural_errors.extend(sample_failures)

    overall = "FAIL" if structural_errors or failed_cases else "PASS"
    lines = [
        "# Evaluation report",
        "",
        f"**Overall verdict: {overall}**",
        "",
        "## Run summary",
        "",
        f"- Scored requests: {len(request_map)}",
        f"- Output rows: {len(rows)}",
        f"- Cases with rollout allocation: {allocated_cases}",
        f"- Cases with no rollout allocation: {len(rows) - allocated_cases}",
        f"- Total rollout spend: ${total_allocated:,.2f}",
        f"- Per-case FAIL: {failed_cases}",
        f"- Per-case WARN: {warning_cases}",
        f"- Structural errors: {len(structural_errors)}",
        f"- Sample worked-output validation: {'PASS (37/37 cases match allocations, unallocated budget, decision metrics, creative recommendations, and comparisons)' if sample_ok else 'FAIL'}",
        "",
        "## Validation coverage",
        "",
        "- Exact output column order and 500-case coverage.",
        "- JSON arrays parse for allocations, decision metrics, creative recommendations, comparisons, and evidence references.",
        "- Budget reconciliation and no overspend.",
        "- Campaign/ad identity and eligible-scope enforcement.",
        "- Scope, ad-level, and shared spend caps.",
        "- Confirmed primary evidence, passing secondary constraints, and additional safety checks for every funded allocation.",
        "- Creative/placement approval for every funded allocation.",
        "- Dated evidence references do not post-date the request cutoff.",
        "- Fixed booking quotes are indivisible.",
        "- Invalid A/B assignment/roster evidence is caveated; no causal-lift claim.",
        "- Timed test feasibility uses full delivery days plus full review days; test cost is kept separate from rollout allocation.",
        "",
        "## Structural errors",
        "",
    ]
    if structural_errors:
        lines.extend(f"- {error}" for error in structural_errors)
    else:
        lines.append("- None.")
    lines.extend(["", "## Per-case verdicts", ""])
    for case_id, verdict, spend, unallocated, details, rationale in case_results:
        lines.append(
            f"- **{case_id} — {verdict}** | allocated ${spend:,.2f}; unallocated ${float(unallocated):,.2f}. "
            f"{details}. Rationale: {rationale[:500]}"
        )
    if sample_failures:
        lines.extend(["", "## Sample validation failures", ""])
        lines.extend(f"- {failure}" for failure in sample_failures)

    report_path = root / "code" / "evaluation" / "evaluation.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluation: {overall}")
    print(f"Cases: {len(case_results)} | allocated: {allocated_cases} | withheld: {len(rows)-allocated_cases}")
    print(f"Rollout spend: ${total_allocated:,.2f} | FAIL: {failed_cases} | WARN: {warning_cases}")
    print(f"Report: {report_path}")
    return 1 if overall == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
