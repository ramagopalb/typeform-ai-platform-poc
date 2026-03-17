"""
Observability Platform for AI-Native Infrastructure
OpenTelemetry-compatible: traces, metrics, structured logs, SLOs,
alert routing, and anomaly detection for distributed AI workloads.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
import time
import math
import hashlib


class SpanStatus(Enum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


class MetricType(Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


class AlertState(Enum):
    FIRING = "firing"
    RESOLVED = "resolved"
    SILENCED = "silenced"
    PENDING = "pending"


class SLOStatus(Enum):
    HEALTHY = "healthy"
    AT_RISK = "at_risk"
    BURNING = "burning"    # consuming error budget too fast
    BREACHED = "breached"


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    name: str
    service: str
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    status: SpanStatus = SpanStatus.OK
    parent_span_id: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)
    events: List[Dict] = field(default_factory=list)

    def duration_ms(self) -> Optional[float]:
        if self.ended_at is None:
            return None
        return (self.ended_at - self.started_at) * 1000.0

    def end(self, status: SpanStatus = SpanStatus.OK,
            error_msg: Optional[str] = None) -> None:
        self.ended_at = time.time()
        self.status = status
        if error_msg:
            self.tags["error.message"] = error_msg

    def add_event(self, name: str, attrs: Optional[Dict[str, str]] = None) -> None:
        self.events.append({
            "name": name,
            "timestamp": time.time(),
            "attributes": attrs or {},
        })

    def is_error(self) -> bool:
        return self.status in (SpanStatus.ERROR, SpanStatus.TIMEOUT)


@dataclass
class Trace:
    trace_id: str
    root_service: str
    spans: List[TraceSpan] = field(default_factory=list)

    def total_duration_ms(self) -> Optional[float]:
        root = self.root_span()
        if root:
            return root.duration_ms()
        return None

    def root_span(self) -> Optional[TraceSpan]:
        roots = [s for s in self.spans if s.parent_span_id is None]
        return roots[0] if roots else None

    def error_spans(self) -> List[TraceSpan]:
        return [s for s in self.spans if s.is_error()]

    def has_error(self) -> bool:
        return bool(self.error_spans())

    def service_map(self) -> Dict[str, int]:
        services: Dict[str, int] = {}
        for span in self.spans:
            services[span.service] = services.get(span.service, 0) + 1
        return services


@dataclass
class MetricSeries:
    name: str
    metric_type: MetricType
    labels: Dict[str, str] = field(default_factory=dict)
    _values: List[Tuple[float, float]] = field(default_factory=list)  # (timestamp, value)

    def record(self, value: float) -> None:
        self._values.append((time.time(), value))

    def latest(self) -> Optional[float]:
        if not self._values:
            return None
        return self._values[-1][1]

    def rate(self, window_seconds: float = 60.0) -> float:
        """Per-second rate over the last window (for counters)."""
        now = time.time()
        window_values = [v for ts, v in self._values if (now - ts) <= window_seconds]
        if len(window_values) < 2:
            return 0.0
        return (window_values[-1] - window_values[0]) / window_seconds

    def percentile(self, p: float) -> Optional[float]:
        if not self._values:
            return None
        sorted_vals = sorted(v for _, v in self._values)
        idx = int(len(sorted_vals) * p)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    def mean(self) -> Optional[float]:
        if not self._values:
            return None
        return sum(v for _, v in self._values) / len(self._values)

    def stddev(self) -> Optional[float]:
        if len(self._values) < 2:
            return None
        m = self.mean()
        variance = sum((v - m) ** 2 for _, v in self._values) / len(self._values)
        return math.sqrt(variance)


@dataclass
class SLO:
    name: str
    service: str
    target_pct: float = 99.9
    window_days: int = 30
    error_budget_consumed_pct: float = 0.0
    total_requests: int = 0
    error_requests: int = 0

    def availability_pct(self) -> float:
        if self.total_requests == 0:
            return 100.0
        return (1.0 - self.error_requests / self.total_requests) * 100.0

    def error_budget_minutes(self) -> float:
        """Total error budget in minutes over the window."""
        window_minutes = self.window_days * 24 * 60
        return window_minutes * (1.0 - self.target_pct / 100.0)

    def remaining_budget_pct(self) -> float:
        return max(0.0, 100.0 - self.error_budget_consumed_pct)

    def burn_rate(self, window_hours: float = 1.0) -> float:
        """How fast the error budget is being consumed relative to expected rate."""
        if self.total_requests == 0:
            return 0.0
        expected_hourly_error_rate = (1.0 - self.target_pct / 100.0)
        actual_error_rate = self.error_requests / self.total_requests
        if expected_hourly_error_rate == 0:
            return float('inf') if actual_error_rate > 0 else 0.0
        return actual_error_rate / expected_hourly_error_rate

    def status(self) -> SLOStatus:
        burn = self.burn_rate()
        if burn >= 14.4:    # 5-min burn rate threshold
            return SLOStatus.BURNING
        if self.availability_pct() < self.target_pct:
            return SLOStatus.BREACHED
        if self.remaining_budget_pct() < 10.0:
            return SLOStatus.AT_RISK
        return SLOStatus.HEALTHY

    def record_request(self, success: bool) -> None:
        self.total_requests += 1
        if not success:
            self.error_requests += 1
            consumed = (self.error_requests / max(1, self.total_requests)) * 100.0
            self.error_budget_consumed_pct = consumed


@dataclass
class AlertRule:
    rule_id: str
    name: str
    service: str
    condition: str            # human-readable condition description
    threshold: float
    comparison: str           # "gt", "lt", "gte", "lte"
    severity: str             # "critical", "warning", "info"
    state: AlertState = AlertState.PENDING
    last_evaluated: float = field(default_factory=time.time)
    firing_since: Optional[float] = None

    def evaluate(self, current_value: float) -> bool:
        ops = {
            "gt": lambda v, t: v > t,
            "lt": lambda v, t: v < t,
            "gte": lambda v, t: v >= t,
            "lte": lambda v, t: v <= t,
        }
        op = ops.get(self.comparison, ops["gt"])
        firing = op(current_value, self.threshold)
        self.last_evaluated = time.time()

        if firing and self.state != AlertState.FIRING:
            self.state = AlertState.FIRING
            self.firing_since = time.time()
        elif not firing and self.state == AlertState.FIRING:
            self.state = AlertState.RESOLVED
            self.firing_since = None
        return firing

    def duration_firing_seconds(self) -> Optional[float]:
        if self.firing_since is None:
            return None
        return time.time() - self.firing_since


class AnomalyDetector:
    """
    Rolling z-score anomaly detection for streaming AI metrics.
    Flags values that deviate significantly from the recent baseline.
    """

    def __init__(self, window_size: int = 100, z_threshold: float = 3.0):
        self.window_size = window_size
        self.z_threshold = z_threshold
        self._values: List[float] = []

    def observe(self, value: float) -> Dict:
        self._values.append(value)
        if len(self._values) > self.window_size:
            self._values.pop(0)

        result = {"value": value, "anomaly": False, "z_score": 0.0}
        if len(self._values) < 10:
            return result

        mean = sum(self._values) / len(self._values)
        variance = sum((v - mean) ** 2 for v in self._values) / len(self._values)
        stddev = math.sqrt(variance)

        if stddev == 0:
            return result

        z_score = abs(value - mean) / stddev
        result["z_score"] = round(z_score, 3)
        result["mean"] = round(mean, 4)
        result["stddev"] = round(stddev, 4)
        result["anomaly"] = z_score >= self.z_threshold
        return result

    def baseline(self) -> Dict:
        if len(self._values) < 2:
            return {"count": len(self._values)}
        mean = sum(self._values) / len(self._values)
        variance = sum((v - mean) ** 2 for v in self._values) / len(self._values)
        return {
            "count": len(self._values),
            "mean": round(mean, 4),
            "stddev": round(math.sqrt(variance), 4),
            "min": min(self._values),
            "max": max(self._values),
        }


class ObservabilityPlatform:
    """Top-level observability layer: traces, metrics, SLOs, alerts, anomalies."""

    def __init__(self):
        self.traces: Dict[str, Trace] = {}
        self.metrics: Dict[str, MetricSeries] = {}
        self.slos: Dict[str, SLO] = {}
        self.alert_rules: Dict[str, AlertRule] = {}
        self.anomaly_detectors: Dict[str, AnomalyDetector] = {}
        self._span_counter = 0

    def start_trace(self, service: str, operation: str) -> TraceSpan:
        trace_id = hashlib.sha256(f"{service}{time.time()}".encode()).hexdigest()[:16]
        self._span_counter += 1
        span_id = f"span-{self._span_counter:06d}"
        span = TraceSpan(trace_id=trace_id, span_id=span_id,
                         name=operation, service=service)
        trace = Trace(trace_id=trace_id, root_service=service, spans=[span])
        self.traces[trace_id] = trace
        return span

    def add_child_span(self, parent: TraceSpan, service: str,
                       operation: str) -> TraceSpan:
        self._span_counter += 1
        span_id = f"span-{self._span_counter:06d}"
        span = TraceSpan(
            trace_id=parent.trace_id,
            span_id=span_id,
            name=operation,
            service=service,
            parent_span_id=parent.span_id,
        )
        if parent.trace_id in self.traces:
            self.traces[parent.trace_id].spans.append(span)
        return span

    def record_metric(self, name: str, value: float,
                      metric_type: MetricType = MetricType.GAUGE,
                      labels: Optional[Dict[str, str]] = None) -> None:
        if name not in self.metrics:
            self.metrics[name] = MetricSeries(
                name=name, metric_type=metric_type, labels=labels or {}
            )
        self.metrics[name].record(value)

        detector = self.anomaly_detectors.get(name)
        if detector:
            detector.observe(value)

    def register_slo(self, slo: SLO) -> None:
        self.slos[slo.name] = slo

    def register_alert(self, rule: AlertRule) -> None:
        self.alert_rules[rule.rule_id] = rule

    def enable_anomaly_detection(self, metric_name: str,
                                  window: int = 100,
                                  z_threshold: float = 3.0) -> None:
        self.anomaly_detectors[metric_name] = AnomalyDetector(window, z_threshold)

    def firing_alerts(self) -> List[AlertRule]:
        return [r for r in self.alert_rules.values() if r.state == AlertState.FIRING]

    def slo_summary(self) -> List[Dict]:
        return [
            {
                "slo": slo.name,
                "service": slo.service,
                "availability_pct": round(slo.availability_pct(), 4),
                "target_pct": slo.target_pct,
                "error_budget_remaining_pct": round(slo.remaining_budget_pct(), 2),
                "burn_rate": round(slo.burn_rate(), 2),
                "status": slo.status().value,
            }
            for slo in self.slos.values()
        ]

    def platform_health(self) -> Dict:
        firing = self.firing_alerts()
        breached = [s for s in self.slos.values()
                    if s.status() in (SLOStatus.BREACHED, SLOStatus.BURNING)]
        return {
            "total_traces": len(self.traces),
            "total_metrics": len(self.metrics),
            "firing_alerts": len(firing),
            "critical_alerts": sum(1 for a in firing if a.severity == "critical"),
            "slos_breached": len(breached),
            "healthy": not firing and not breached,
        }
