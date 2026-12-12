"""Phase 2 shadow diagnostics. No HTTP, scientific extraction or notification.

Persist only aggregate counters and compact current-member evidence in the
existing Run metrics JSON. Baseline uses bounded earlier natural Run samples.
All thresholds are provisional, not approved for live alerts or eligibility.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
import sys
import time

VERSION = "health-shadow-v1"
FIELDS = ("price_source", "city", "brand_model_raw", "mileage", "title", "production_year")
SIGNALS = ("extraction_errors", "schema_warnings", *FIELDS, "default_date_signal")
MAX_TOKENS = 20000
BASELINE_LIMIT = 32
MIN_RUNS = 5
MIN_BASELINE = 150
MIN_CURRENT = 30


def observe(monitor, method, *args):
    """Monitoring failures never enter canonical retry/processing paths."""
    if monitor is not None:
        try:
            return getattr(monitor, method)(*args)
        except Exception:
            monitor.incomplete = True


def optional_error_code(exc):
    """Safe bounded categories: no exception strings, SQL or credentials."""
    original = getattr(exc, "orig", exc)
    code = getattr(original, "pgcode", None) or getattr(original, "sqlstate", None)
    if code == "57014":
        return "STATEMENT_TIMEOUT_OR_CANCEL"
    if code == "55P03":
        return "LOCK_UNAVAILABLE"
    if getattr(exc, "connection_invalidated", False):
        return "CONNECTION_INVALIDATED"
    return "DATABASE_ERROR" if code else "READ_ERROR"


def _peak_rss_bytes():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform.startswith("linux"):
            return int(value * 1024)
        if sys.platform == "darwin":
            return int(value)
    except (ImportError, OSError, AttributeError, ValueError):
        pass
    return None


class HealthMonitor:
    def __init__(self):
        self.incomplete = False
        self.crawl = Counter()
        self.list_pages = set()
        self.bad_pages = set()
        self.bad_streak = Counter()
        self.checkpointed = set()
        self.detail_tokens = set()
        self.detail_bad = set()
        self.detail_unresolved = set()
        self.extraction = {}
        self.stages = {}
        self.stage_start = {}
        self.optional_errors = Counter()

    def note_optional_error(self, name, exc):
        self.optional_errors[f"{name}:{optional_error_code(exc)}"] += 1

    def start_stage(self, name):
        self.stage_start[name] = (time.perf_counter(), time.process_time())

    def end_stage(self, name):
        if name in self.stage_start:
            wall, cpu = self.stage_start.pop(name)
            self.stages[name] = {"wall_seconds": round(time.perf_counter()-wall, 6),
                                 "cpu_seconds": round(time.process_time()-cpu, 6),
                                 "process_peak_rss_bytes": _peak_rss_bytes()}

    def list_attempt(self, page):
        self.crawl["list_calls"] += 1
        self.list_pages.add(page)

    def list_status(self, status):
        if type(status) is int:
            self.crawl[f"list_http_{status}" if status in (429, 503) else
                       "list_http_2xx" if 200 <= status < 300 else "list_http_other"] += 1

    def list_payload(self, page, data):
        widgets = data.get("list_widgets") if isinstance(data, dict) else None
        valid = isinstance(widgets, list) and all(isinstance(w, dict) and (
            w.get("widget_type") != "POST_ROW" or
            (isinstance(w.get("data"), dict) and isinstance(w["data"].get("token"), str)
             and bool(w["data"]["token"].strip()))
        ) for w in widgets)
        if valid:
            self.bad_streak.pop(page, None)
            self.checkpointed.discard(page)
            self.crawl["list_shape_valid"] += 1
        else:
            self.list_schema_failure(page)

    def list_schema_failure(self, page):
        self.crawl["list_schema_attempts"] += 1
        self.bad_pages.add(page)
        self.bad_streak[page] += 1

    def list_error(self, page, step):
        # JSON parsing of a successful response is separate from network/HTTP.
        if step == "json":
            self.crawl["list_json_errors"] += 1
            self.list_schema_failure(page)
        elif step == "http":
            self.crawl["list_transport_or_http_errors"] += 1
        else:
            self.crawl["list_other_failures"] += 1

    def checkpoint(self, page):
        if self.bad_streak[page] >= 3 and page not in self.checkpointed:
            self.checkpointed.add(page)
            # Diagnostic before existing retry sleep, no external dispatch.
            self.crawl["critical_checkpoints"] += 1
            print(f"HEALTH SHADOW: persistent_list_shape page={page} "
                  f"observations={self.bad_streak[page]}", flush=True)

    def detail_attempt(self, token):
        self.crawl["detail_calls"] += 1
        if token in self.detail_tokens or len(self.detail_tokens) < MAX_TOKENS:
            self.detail_tokens.add(token)
        else:
            self.incomplete = True

    def detail_status(self, status):
        if type(status) is int:
            self.crawl[f"detail_http_{status}" if status in (429, 503) else
                       "detail_http_2xx" if 200 <= status < 300 else "detail_http_other"] += 1

    def detail_error(self, step):
        self.crawl["detail_json_errors" if step == "json" else "detail_transport_errors"] += 1

    def detail_result(self, token, raw, schema_bad):
        if schema_bad:
            self.crawl["detail_schema_attempts"] += 1
        if raw is None:
            self.crawl["detail_unresolved_attempts"] += 1
        if token in self.detail_tokens:
            if schema_bad:
                self.detail_bad.add(token)
            if raw is None or schema_bad:
                self.detail_unresolved.add(token)
            else:
                self.detail_unresolved.discard(token)

    def record_extraction(self, token, health, features):
        """Consume existing extractor diagnostics, never reparse/re-extract Raw.

        Ever affected per distinct token for rates, first/last observations
        retained for current members. Failed attempts have no missing-field
        denominator; default-date equality is only a signal.
        """
        if token not in self.extraction and len(self.extraction) >= MAX_TOKENS:
            self.incomplete = True
            return
        success = features is not None
        flags = set(health.get("missing", ())) & set(FIELDS) if success else {"extraction_errors"}
        if not success or flags:
            flags.add("schema_warnings")
        if success and features.get("publish_date") == "1405-02-23":
            flags.add("default_date_signal")
        now = datetime.now(timezone.utc).isoformat()
        item = self.extraction.setdefault(token, {"first_at": now, "first_signals": sorted(flags),
            "last_at": now, "last_signals": [], "ever": set(), "attempts": Counter(), "successful": 0,
            "observations": 0})
        item["last_at"] = now
        item["last_signals"] = sorted(flags)
        item["ever"].update(flags)
        item["attempts"].update(flags)
        item["observations"] += 1
        item["successful"] += int(success)

    def crawl_summary(self):
        return {"counts": {key: self.crawl[key] for key in (
                    "list_calls", "list_http_2xx", "list_http_429", "list_http_503", "list_http_other",
                    "list_shape_valid", "list_schema_attempts", "list_json_errors",
                    "list_transport_or_http_errors", "list_other_failures", "critical_checkpoints",
                    "detail_calls", "detail_http_2xx", "detail_http_429", "detail_http_503", "detail_http_other",
                    "detail_json_errors", "detail_transport_errors", "detail_schema_attempts",
                    "detail_unresolved_attempts")}, "unique_list_pages": len(self.list_pages),
                "unique_list_schema_pages": len(self.bad_pages),
                "persistent_list_schema_pages": sum(n >= 3 for n in self.bad_streak.values()),
                "unique_detail_tokens": len(self.detail_tokens),
                "unique_detail_schema_tokens": len(self.detail_bad),
                "unresolved_detail_tokens": len(self.detail_unresolved),
                "http_transport_attempts": None, "collection_complete": not self.incomplete}

    def _aggregate(self, tokens):
        rows = [self.extraction[t] for t in tokens if t in self.extraction]
        count = len(rows)
        successful = sum(item["successful"] > 0 for item in rows)
        attempts = Counter()
        unique = Counter()
        for item in rows:
            attempts.update(item["attempts"])
            unique.update(item["ever"])
        return {"unique_attempted": count, "unique_extracted": successful,
                "extraction_attempts": sum(item["observations"] for item in rows),
                "successful_attempts": sum(item["successful"] for item in rows),
                "unique_affected": {key: unique[key] for key in SIGNALS},
                "affected_attempts": {key: attempts[key] for key in SIGNALS}}

    def report(self, outcomes, baseline, *, natural=False, collector_complete=True, evidence_valid=True):
        cohort = set(outcomes)
        member = self._aggregate(cohort)
        backlog = self._aggregate(set(self.extraction) - cohort)
        complete = not self.incomplete and collector_complete
        sample = {"version": VERSION, "eligible": bool(natural and complete and evidence_valid and
                  member["unique_attempted"] == len(cohort) and member["unique_extracted"] == len(cohort)
                  and not self.bad_pages and not self.detail_bad and not self.crawl["detail_json_errors"]),
                  "member": member}
        evidence = {}
        for token in cohort & self.extraction.keys():
            item = self.extraction[token]
            evidence[token] = {"first_at": item["first_at"], "last_at": item["last_at"],
                               "first_signals": item["first_signals"], "last_signals": item["last_signals"],
                               "ever_signals": sorted(item["ever"]), "attempts": item["observations"],
                               "outcome": outcomes[token]}
        crawl = self.crawl_summary()
        assessment = evaluate_extraction_health(member, crawl, baseline, complete=complete and evidence_valid,
                                                expected_members=len(cohort))
        return {"version": VERSION, "mode": "SHADOW", "collection_complete": complete,
                "crawl": crawl, "members": member, "observed_backlog": backlog,
                "unobserved_members": len(cohort) - member["unique_attempted"],
                "member_evidence": evidence, "baseline_sample": sample, "assessment": assessment,
                "cohort_evidence_valid": evidence_valid,
                "stages": dict(self.stages), "optional_read_errors": dict(self.optional_errors),
                "date_source": "DEFAULT_EQUALITY_ONLY_NOT_SOURCE_PROOF"}

    def crawl_report(self):
        # Until processing completes, no valid extraction cohort exists.
        return {"version": VERSION, "mode": "SHADOW", "collection_complete": not self.incomplete,
                "crawl": self.crawl_summary(), "members": None, "observed_backlog": None,
                "stages": dict(self.stages), "assessment": evaluate_extraction_health(
                    self._aggregate(()), self.crawl_summary(), None, complete=False, expected_members=0)}


def _denominator(sample, key):
    return sample["unique_attempted"] if key in ("extraction_errors", "schema_warnings") else sample["unique_extracted"]


def build_baseline(samples):
    """Pool counts only from complete, eligible natural member cohorts."""
    counts, denominators = Counter(), Counter()
    runs = 0
    for sample in samples:
        if not isinstance(sample, dict) or sample.get("version") != VERSION or sample.get("eligible") is not True:
            continue
        try:
            member = sample["member"]
            pairs = [(key, member["unique_affected"][key], _denominator(member, key)) for key in SIGNALS]
            if not all(type(a) is int and type(n) is int and 0 <= a <= n for _, a, n in pairs):
                continue
            if member["unique_extracted"] != member["unique_attempted"] or not member["unique_attempted"]:
                continue
        except (KeyError, TypeError):
            continue
        runs += 1
        for key, a, n in pairs:
            counts[key] += a
            denominators[key] += n
    return {"runs": runs, "affected": dict(counts), "denominators": dict(denominators)}


def load_baseline(db, row):
    """At most 32 preceding successful scheduled runs over 14 operational days.

    Project JSON path only; do not load per-member evidence or canonical history.
    Called inside optional savepoint by Phase 1B finalization.
    """
    from sqlalchemy import select
    from core.operational_models import cycle_runs as runs
    samples = db.execute(select(runs.c.metrics["health"]["baseline_sample"].as_json()).where(
        runs.c.run_id != row["run_id"], runs.c.job_name == row["job_name"],
        runs.c.schedule_version == row["schedule_version"], runs.c.trigger_type == "SCHEDULED",
        runs.c.run_status == "SUCCESS", runs.c.tracking_integrity == "VALID",
        runs.c.finished_at < row["started_at"],
        runs.c.operational_day >= row["operational_day"] - timedelta(days=14),
    ).order_by(runs.c.finished_at.desc(), runs.c.run_id).limit(BASELINE_LIMIT)).scalars().all()
    return build_baseline(samples)


def evaluate_extraction_health(member, crawl, baseline, *, complete, expected_members):
    """Provisional shadow severity; never asserts a confirmed Divar change."""
    reasons = []
    rates = {}
    critical = crawl["persistent_list_schema_pages"] > 0
    if critical:
        reasons.append("PERSISTENT_LIST_SHAPE_SUSPECTED")
    warning = bool(crawl["unique_list_schema_pages"] or crawl["unique_detail_schema_tokens"]
                   or crawl["counts"].get("detail_json_errors", 0))
    if warning:
        reasons.append("CRAWL_SHAPE_SUSPECTED")
    ready = bool(complete and member["unique_attempted"] == expected_members and baseline and
                 baseline["runs"] >= MIN_RUNS)
    for key in SIGNALS:
        n = _denominator(member, key)
        a = member["unique_affected"][key]
        rate = a/n if n else None
        bn = baseline["denominators"].get(key, 0) if baseline else 0
        ba = baseline["affected"].get(key, 0) if baseline else 0
        br = ba/bn if bn else None
        rates[key] = {"affected": a, "n": n, "rate": rate, "baseline_n": bn,
                      "baseline_rate": br}
        enough = n >= MIN_CURRENT and bn >= MIN_BASELINE
        if key in ("extraction_errors", "price_source") and complete and n >= MIN_CURRENT and rate >= .5:
            critical = True
            reasons.append(f"HIGH_{key.upper()}_RATE_SUSPECTED")
        if ready and enough and rate - br >= .15 and rate >= 2*br:
            warning = True
            reasons.append(f"ELEVATED_{key.upper()}_RATE")
    ready = bool(ready and all(r["n"] >= MIN_CURRENT and r["baseline_n"] >= MIN_BASELINE for r in rates.values()))
    severity = "CRITICAL" if critical else "WARNING" if warning else "NORMAL" if ready else "INSUFFICIENT_DATA"
    if not ready:
        reasons.append("BASELINE_OR_SAMPLE_INSUFFICIENT")
    return {"severity": severity, "reason_codes": reasons, "rates": rates,
            "baseline_runs": baseline["runs"] if baseline else None,
            "baseline_available": baseline is not None, "threshold_policy": "PROVISIONAL_SHADOW_ONLY",
            "live_alert_authorized": False, "evaluation_authorized": False}
