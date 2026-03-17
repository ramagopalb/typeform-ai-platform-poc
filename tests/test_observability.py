"""Tests for observability.py — OTel-compatible observability for AI-native infra."""
import pytest
import time
from observability import (
    TraceSpan, Trace, MetricSeries, SLO, AlertRule, AnomalyDetector,
    ObservabilityPlatform, SpanStatus, MetricType, AlertState, SLOStatus,
)


# ── TraceSpan ─────────────────────────────────────────────────────────────────

class TestTraceSpan:
    def _span(self, status=SpanStatus.OK):
        return TraceSpan("trace-1", "span-1", "http.request", "api-gateway",
                         status=status)

    def test_duration_none_before_end(self):
        s = self._span()
        assert s.duration_ms() is None

    def test_duration_after_end(self):
        s = self._span()
        s.started_at = time.time() - 0.1
        s.end()
        dur = s.duration_ms()
        assert dur is not None
        assert dur >= 100

    def test_end_sets_status(self):
        s = self._span()
        s.end(SpanStatus.ERROR, "connection refused")
        assert s.status == SpanStatus.ERROR
        assert "error.message" in s.tags

    def test_is_error_for_error_status(self):
        s = self._span(SpanStatus.ERROR)
        assert s.is_error()

    def test_is_error_for_timeout(self):
        s = self._span(SpanStatus.TIMEOUT)
        assert s.is_error()

    def test_not_error_for_ok(self):
        s = self._span(SpanStatus.OK)
        assert not s.is_error()

    def test_add_event(self):
        s = self._span()
        s.add_event("db.query", {"sql": "SELECT 1"})
        assert len(s.events) == 1
        assert s.events[0]["name"] == "db.query"


# ── Trace ─────────────────────────────────────────────────────────────────────

class TestTrace:
    def _trace(self):
        root = TraceSpan("t1", "s1", "root", "api")
        child = TraceSpan("t1", "s2", "db.query", "db", parent_span_id="s1")
        return Trace("t1", "api", spans=[root, child])

    def test_root_span(self):
        t = self._trace()
        root = t.root_span()
        assert root is not None
        assert root.parent_span_id is None

    def test_total_duration_from_root(self):
        t = self._trace()
        root = t.root_span()
        root.started_at = time.time() - 0.1
        root.end()
        dur = t.total_duration_ms()
        assert dur is not None

    def test_error_spans(self):
        t = self._trace()
        t.spans[1].status = SpanStatus.ERROR
        assert len(t.error_spans()) == 1

    def test_has_error(self):
        t = self._trace()
        t.spans[0].status = SpanStatus.ERROR
        assert t.has_error()

    def test_no_error_when_all_ok(self):
        t = self._trace()
        assert not t.has_error()

    def test_service_map(self):
        t = self._trace()
        smap = t.service_map()
        assert "api" in smap
        assert "db" in smap


# ── MetricSeries ──────────────────────────────────────────────────────────────

class TestMetricSeries:
    def _series(self):
        return MetricSeries("http.latency", MetricType.HISTOGRAM)

    def test_latest_none_when_empty(self):
        s = self._series()
        assert s.latest() is None

    def test_latest_returns_last_value(self):
        s = self._series()
        s.record(10.0)
        s.record(20.0)
        assert s.latest() == 20.0

    def test_mean_single_value(self):
        s = self._series()
        s.record(42.0)
        assert s.mean() == 42.0

    def test_mean_multiple_values(self):
        s = self._series()
        for v in [10.0, 20.0, 30.0]:
            s.record(v)
        assert s.mean() == pytest.approx(20.0)

    def test_percentile_p50(self):
        s = self._series()
        for v in range(1, 101):
            s.record(float(v))
        p50 = s.percentile(0.50)
        assert 49 <= p50 <= 51

    def test_stddev_none_for_single_value(self):
        s = self._series()
        s.record(5.0)
        assert s.stddev() is None

    def test_stddev_zero_for_same_values(self):
        s = self._series()
        for _ in range(5):
            s.record(10.0)
        assert s.stddev() == pytest.approx(0.0, abs=1e-9)


# ── SLO ───────────────────────────────────────────────────────────────────────

class TestSLO:
    def _slo(self, target=99.9, total=0, errors=0):
        slo = SLO("uptime", "api-service", target_pct=target)
        slo.total_requests = total
        slo.error_requests = errors
        return slo

    def test_availability_100_no_requests(self):
        slo = self._slo()
        assert slo.availability_pct() == 100.0

    def test_availability_99_percent(self):
        slo = self._slo(total=1000, errors=10)
        assert slo.availability_pct() == pytest.approx(99.0)

    def test_error_budget_minutes_positive(self):
        slo = self._slo(target=99.9)
        budget = slo.error_budget_minutes()
        assert budget > 0

    def test_remaining_budget_100_when_no_errors(self):
        slo = self._slo()
        assert slo.remaining_budget_pct() == 100.0

    def test_healthy_status_when_fine(self):
        slo = self._slo(total=1000, errors=0)
        assert slo.status() == SLOStatus.HEALTHY

    def test_breached_or_burning_when_below_target(self):
        # With many errors the SLO is either BREACHED or BURNING (high burn rate)
        slo = self._slo(target=99.9, total=1000, errors=200)
        assert slo.status() in (SLOStatus.BREACHED, SLOStatus.BURNING)

    def test_record_request_updates_totals(self):
        slo = self._slo()
        slo.record_request(success=True)
        slo.record_request(success=False)
        assert slo.total_requests == 2
        assert slo.error_requests == 1

    def test_burn_rate_zero_no_requests(self):
        slo = self._slo()
        assert slo.burn_rate() == 0.0

    def test_burn_rate_high_when_many_errors(self):
        slo = self._slo(target=99.9, total=100, errors=50)
        assert slo.burn_rate() > 1.0


# ── AlertRule ─────────────────────────────────────────────────────────────────

class TestAlertRule:
    def _rule(self, threshold=100.0, comparison="gt"):
        return AlertRule("r1", "High Latency", "api-svc",
                         "p99 > threshold", threshold, comparison,
                         severity="critical")

    def test_alert_fires_when_value_exceeds_threshold(self):
        r = self._rule(threshold=100.0, comparison="gt")
        firing = r.evaluate(150.0)
        assert firing
        assert r.state == AlertState.FIRING

    def test_alert_not_firing_below_threshold(self):
        r = self._rule(threshold=100.0, comparison="gt")
        firing = r.evaluate(50.0)
        assert not firing
        assert r.state != AlertState.FIRING

    def test_alert_resolves_when_value_drops(self):
        r = self._rule(threshold=100.0)
        r.evaluate(150.0)   # fires
        r.evaluate(50.0)    # resolves
        assert r.state == AlertState.RESOLVED

    def test_lt_comparison(self):
        r = self._rule(threshold=10.0, comparison="lt")
        assert r.evaluate(5.0)

    def test_gte_comparison_at_threshold(self):
        r = self._rule(threshold=100.0, comparison="gte")
        assert r.evaluate(100.0)

    def test_lte_comparison_at_threshold(self):
        r = self._rule(threshold=100.0, comparison="lte")
        assert r.evaluate(100.0)

    def test_firing_since_set_on_fire(self):
        r = self._rule()
        r.evaluate(200.0)
        assert r.firing_since is not None

    def test_firing_duration_nonzero(self):
        r = self._rule()
        r.evaluate(200.0)
        time.sleep(0.01)
        dur = r.duration_firing_seconds()
        assert dur is not None
        assert dur >= 0.01


# ── AnomalyDetector ───────────────────────────────────────────────────────────

class TestAnomalyDetector:
    def test_no_anomaly_with_few_observations(self):
        det = AnomalyDetector(window_size=100, z_threshold=3.0)
        for _ in range(5):
            result = det.observe(1.0)
        assert not result["anomaly"]

    def test_anomaly_detected_on_spike(self):
        det = AnomalyDetector(window_size=100, z_threshold=3.0)
        for _ in range(50):
            det.observe(10.0)
        result = det.observe(10000.0)
        assert result["anomaly"]

    def test_z_score_zero_for_constant(self):
        det = AnomalyDetector(window_size=50)
        for _ in range(50):
            det.observe(5.0)
        result = det.observe(5.0)
        assert result["z_score"] == pytest.approx(0.0, abs=0.01)

    def test_baseline_has_mean_and_stddev(self):
        det = AnomalyDetector()
        for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]:
            det.observe(v)
        baseline = det.baseline()
        assert "mean" in baseline
        assert "stddev" in baseline

    def test_window_evicts_old_values(self):
        det = AnomalyDetector(window_size=10)
        for v in range(20):
            det.observe(float(v))
        baseline = det.baseline()
        assert baseline["count"] == 10


# ── ObservabilityPlatform ─────────────────────────────────────────────────────

class TestObservabilityPlatform:
    def _platform(self):
        return ObservabilityPlatform()

    def test_start_trace_returns_span(self):
        platform = self._platform()
        span = platform.start_trace("api-svc", "http.request")
        assert span.trace_id in platform.traces

    def test_add_child_span(self):
        platform = self._platform()
        root = platform.start_trace("api-svc", "root")
        child = platform.add_child_span(root, "db-svc", "db.query")
        assert child.parent_span_id == root.span_id
        trace = platform.traces[root.trace_id]
        assert len(trace.spans) == 2

    def test_record_metric_stores_series(self):
        platform = self._platform()
        platform.record_metric("http.latency", 50.0, MetricType.HISTOGRAM)
        assert "http.latency" in platform.metrics

    def test_record_metric_creates_series_once(self):
        platform = self._platform()
        platform.record_metric("ctr", 1.0, MetricType.COUNTER)
        platform.record_metric("ctr", 2.0, MetricType.COUNTER)
        assert len(platform.metrics) == 1

    def test_slo_registered(self):
        platform = self._platform()
        slo = SLO("uptime", "api-svc")
        platform.register_slo(slo)
        assert "uptime" in platform.slos

    def test_firing_alerts_empty_initially(self):
        platform = self._platform()
        assert platform.firing_alerts() == []

    def test_firing_alerts_detected(self):
        platform = self._platform()
        rule = AlertRule("r1", "High CPU", "svc", "cpu > 90", 90.0, "gt", "critical")
        platform.register_alert(rule)
        rule.evaluate(95.0)
        assert len(platform.firing_alerts()) == 1

    def test_anomaly_detection_enabled(self):
        platform = self._platform()
        platform.enable_anomaly_detection("latency", window=50)
        platform.record_metric("latency", 10.0)
        assert "latency" in platform.anomaly_detectors

    def test_slo_summary_includes_status(self):
        platform = self._platform()
        slo = SLO("uptime", "api-svc", target_pct=99.9)
        platform.register_slo(slo)
        summary = platform.slo_summary()
        assert len(summary) == 1
        assert "status" in summary[0]

    def test_platform_health_healthy_initially(self):
        platform = self._platform()
        health = platform.platform_health()
        assert health["healthy"]

    def test_platform_health_detects_firing(self):
        platform = self._platform()
        rule = AlertRule("r1", "Error", "svc", "err > 0", 0.0, "gt", "critical")
        platform.register_alert(rule)
        rule.evaluate(1.0)
        health = platform.platform_health()
        assert not health["healthy"]

    def test_platform_health_detects_slo_breach(self):
        platform = self._platform()
        slo = SLO("uptime", "api-svc", target_pct=99.9)
        slo.total_requests = 100
        slo.error_requests = 50
        platform.register_slo(slo)
        health = platform.platform_health()
        assert not health["healthy"]
