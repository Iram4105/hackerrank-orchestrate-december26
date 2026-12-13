"""Local evidence-retrieval tools for the December Orchestrate campaign dataset.

The tools are deterministic, read-only wrappers over the supplied CSV, SQLite,
campaign-brief, and media files. All historical lookups accept an explicit as_of
cutoff; no report published after that cutoff is returned.
"""
from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any


TABLE_FILES = {
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ads": "ads.sqlite",
    "ab_tests": "ab_tests.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_sqlite_rows(path: Path, table: str) -> list[dict[str, Any]]:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in connection.execute(f'SELECT * FROM "{table}"')]
    finally:
        connection.close()


class CampaignData:
    """Indexed, read-only access to the complete supplied evidence pack."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.dataset = self.root / "dataset"
        self.media_root = self.dataset / "media"
        self.requests = read_csv_rows(self.dataset / "marketing_requests.csv")
        self.sample_requests = read_csv_rows(self.dataset / "sample_marketing_requests.csv")
        self.sample_output = read_csv_rows(self.dataset / "sample_output.csv")

        self.tables: dict[str, list[dict[str, Any]]] = {}
        for logical_name, filename in TABLE_FILES.items():
            self.tables[logical_name] = read_sqlite_rows(
                self.dataset / filename, logical_name
            )

        self.scopes = self.tables["case_scopes"]
        self.deliveries = self.tables["delivery_report"]
        self.outcomes = self.tables["outcome_reports"]
        self.secondaries = self.tables["secondary_reports"]
        self.limits = self.tables["ad_limits"]
        self.ads = self.tables["ads"]
        self.ab_tests = self.tables["ab_tests"]
        self.video_segments = self.tables["video_segment_metrics"]

        self.scope_by_id = {row["scope_id"]: row for row in self.scopes}
        self.ad_by_id = {row["ad_id"]: row for row in self.ads}
        self.delivery_by_id = {row["delivery_id"]: row for row in self.deliveries}

        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.scopes:
            if row.get("case_id"):
                self.scopes_by_case[row["case_id"]].append(row)

        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.deliveries:
            self.deliveries_by_scope[row["scope_id"]].append(row)

        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.outcomes:
            self.outcomes_by_delivery[row["delivery_id"]].append(row)

        self.secondaries_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.secondaries:
            self.secondaries_by_delivery[row["delivery_id"]].append(row)

        self.limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in self.limits:
            self.limits_by_pair[(row["scope_id"], row["ad_id"])].append(row)

        self.ab_by_comparison: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.ab_tests:
            self.ab_by_comparison[row["comparison_id"]].append(row)

        self.video_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.video_segments:
            self.video_by_delivery[row["delivery_id"]].append(row)

        self.briefs: dict[str, dict[str, Any]] = {}
        briefs_dir = self.dataset / "campaign_briefs"
        for path in briefs_dir.glob("*.md"):
            text = path.read_text(encoding="utf-8")
            import re
            match = re.search(r"Campaign ID\s*`([^`]+)`", text)
            if match:
                self.briefs[match.group(1)] = {
                    "path": str(path.relative_to(self.root)),
                    "text": text,
                }

    def scopes_for_case(self, case_id: str) -> list[dict[str, Any]]:
        return list(self.scopes_by_case.get(case_id, []))

    def deliveries_for_scopes(
        self, scope_ids: set[str], as_of: str
    ) -> list[dict[str, Any]]:
        result = []
        for scope_id in scope_ids:
            for row in self.deliveries_by_scope.get(scope_id, []):
                if row["delivery_date"] <= as_of:
                    result.append(row)
        return sorted(result, key=lambda r: (r["delivery_date"], r["delivery_id"]))

    def latest_outcome(
        self, delivery_id: str, event: str, as_of: str
    ) -> dict[str, Any] | None:
        rows = [
            row for row in self.outcomes_by_delivery.get(delivery_id, [])
            if row["event"] == event
            and row["stage"] == "outcome"
            and row["reported_on"] <= as_of
        ]
        return max(rows, key=lambda r: (r["reported_on"], r["report_id"])) if rows else None

    def latest_event(
        self, delivery_id: str, event: str, as_of: str
    ) -> dict[str, Any] | None:
        rows = [
            row for row in self.outcomes_by_delivery.get(delivery_id, [])
            if row["event"] == event and row["reported_on"] <= as_of
        ]
        return max(rows, key=lambda r: (r["reported_on"], r["report_id"])) if rows else None

    def latest_secondary(
        self, delivery_id: str, metric: str, as_of: str
    ) -> dict[str, Any] | None:
        rows = [
            row for row in self.secondaries_by_delivery.get(delivery_id, [])
            if row["metric"] == metric and row["reported_on"] <= as_of
        ]
        return max(rows, key=lambda r: (r["reported_on"], r["report_id"])) if rows else None

    def latest_limit(
        self, scope_id: str, ad_id: str, as_of: str
    ) -> dict[str, Any] | None:
        rows = [
            row for row in self.limits_by_pair.get((scope_id, ad_id), [])
            if row["reported_on"] <= as_of and row["effective_on"] <= as_of
        ]
        return max(
            rows,
            key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]),
        ) if rows else None

    def comparisons_for_case(
        self, scope_ids: set[str], as_of: str
    ) -> list[tuple[str, list[dict[str, Any]]]]:
        relevant: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.ab_tests:
            if row["reported_on"] > as_of:
                continue
            delivery = self.delivery_by_id.get(row["delivery_id"])
            if delivery and delivery["scope_id"] in scope_ids and delivery["delivery_date"] <= as_of:
                relevant[row["comparison_id"]].append(row)
        return [
            (comparison_id, sorted(rows, key=lambda r: (r["arm_id"], r["delivery_id"])))
            for comparison_id, rows in sorted(relevant.items())
        ]

    def video_for_delivery(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        return sorted(
            [
                row for row in self.video_by_delivery.get(delivery_id, [])
                if row["reported_on"] <= as_of
            ],
            key=lambda r: (r["segment_start_ms"], r["segment_end_ms"]),
        )

    def brief_for_campaign(self, campaign_id: str) -> dict[str, Any] | None:
        return self.briefs.get(campaign_id)

    def media_paths_for_ad(self, ad_id: str) -> list[str]:
        ad = self.ad_by_id.get(ad_id) or {}
        value = ad.get("media_path") or ""
        return [part.strip() for part in str(value).splitlines() if part.strip()]

    def get_peer_delivery(self, delivery_id: str) -> dict[str, Any] | None:
        return self.delivery_by_id.get(delivery_id)

    def validate_referential_integrity(self) -> dict[str, int]:
        delivery_ids = set(self.delivery_by_id)
        scope_ids = set(self.scope_by_id)
        ad_ids = set(self.ad_by_id)
        return {
            "delivery_scope_orphans": sum(r["scope_id"] not in scope_ids for r in self.deliveries),
            "delivery_ad_orphans": sum(r["ad_id"] not in ad_ids for r in self.deliveries),
            "outcome_delivery_orphans": sum(r["delivery_id"] not in delivery_ids for r in self.outcomes),
            "secondary_delivery_orphans": sum(r["delivery_id"] not in delivery_ids for r in self.secondaries),
            "video_delivery_orphans": sum(r["delivery_id"] not in delivery_ids for r in self.video_segments),
            "ab_delivery_orphans": sum(r["delivery_id"] not in delivery_ids for r in self.ab_tests),
        }
