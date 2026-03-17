"""
Deployment Platform Primitives for AI-Native Services
Abstracts Kubernetes-style deployments: rollouts, canary releases,
health gates, rollback triggers, service mesh routing, and
compute orchestration for agent-based architectures.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
import time
import math


class RolloutStrategy(Enum):
    RECREATE = "recreate"
    ROLLING = "rolling_update"
    CANARY = "canary"
    BLUE_GREEN = "blue_green"


class DeploymentPhase(Enum):
    PENDING = "pending"
    PROGRESSING = "progressing"
    STABLE = "stable"
    DEGRADED = "degraded"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


class ServiceType(Enum):
    INFERENCE = "inference"    # model serving, agent endpoints
    STREAMING = "streaming"    # Kafka consumers, NATS subscribers
    GATEWAY = "gateway"        # API entry points
    WORKER = "worker"          # background job processors


@dataclass
class ContainerSpec:
    image: str
    tag: str
    cpu_request_m: int = 250        # millicores
    cpu_limit_m: int = 1000
    memory_request_mb: int = 256
    memory_limit_mb: int = 1024
    env: Dict[str, str] = field(default_factory=dict)
    ports: List[int] = field(default_factory=list)
    liveness_path: str = "/healthz"
    readiness_path: str = "/readyz"

    def image_ref(self) -> str:
        return f"{self.image}:{self.tag}"

    def resource_ratio(self) -> float:
        """Request-to-limit ratio (higher = more predictable performance)."""
        cpu_ratio = self.cpu_request_m / self.cpu_limit_m
        mem_ratio = self.memory_request_mb / self.memory_limit_mb
        return (cpu_ratio + mem_ratio) / 2.0


@dataclass
class DeploymentSpec:
    name: str
    namespace: str
    service_type: ServiceType
    container: ContainerSpec
    replicas: int = 2
    min_replicas: int = 1
    max_replicas: int = 10
    strategy: RolloutStrategy = RolloutStrategy.ROLLING
    max_surge: int = 1
    max_unavailable: int = 0
    labels: Dict[str, str] = field(default_factory=dict)
    annotations: Dict[str, str] = field(default_factory=dict)

    def is_ha(self) -> bool:
        return self.replicas >= 2 and self.min_replicas >= 2

    def scale_headroom(self) -> int:
        return self.max_replicas - self.replicas


@dataclass
class ReplicaSet:
    revision: int
    spec: DeploymentSpec
    ready_replicas: int = 0
    available_replicas: int = 0
    created_at: float = field(default_factory=time.time)

    def is_ready(self) -> bool:
        return self.ready_replicas >= self.spec.replicas

    def availability_pct(self) -> float:
        if self.spec.replicas == 0:
            return 100.0
        return (self.available_replicas / self.spec.replicas) * 100.0


@dataclass
class CanaryRelease:
    deployment_name: str
    stable_tag: str
    canary_tag: str
    canary_weight_pct: int = 10
    success_rate_threshold: float = 0.99
    latency_p99_ms_threshold: float = 500.0
    observation_window_seconds: float = 300.0
    started_at: float = field(default_factory=time.time)

    # rolling metrics
    canary_requests: int = 0
    canary_errors: int = 0
    canary_latencies_ms: List[float] = field(default_factory=list)

    def error_rate(self) -> float:
        if self.canary_requests == 0:
            return 0.0
        return self.canary_errors / self.canary_requests

    def success_rate(self) -> float:
        return 1.0 - self.error_rate()

    def p99_latency_ms(self) -> Optional[float]:
        if not self.canary_latencies_ms:
            return None
        sorted_l = sorted(self.canary_latencies_ms)
        idx = int(len(sorted_l) * 0.99)
        return sorted_l[idx]

    def should_promote(self) -> bool:
        elapsed = time.time() - self.started_at
        if elapsed < self.observation_window_seconds:
            return False
        if self.canary_requests < 100:
            return False
        p99 = self.p99_latency_ms()
        if p99 is None or p99 > self.latency_p99_ms_threshold:
            return False
        return self.success_rate() >= self.success_rate_threshold

    def should_rollback(self) -> bool:
        if self.canary_requests < 10:
            return False
        return self.success_rate() < self.success_rate_threshold * 0.95


class HorizontalPodAutoscaler:
    """
    Replica count recommendation based on CPU utilisation or custom metrics.
    Supports scale-up/scale-down with cooldown periods.
    """

    def __init__(self, target_cpu_utilisation: float = 70.0,
                 scale_up_cooldown: float = 60.0,
                 scale_down_cooldown: float = 300.0):
        self.target_cpu_utilisation = target_cpu_utilisation
        self.scale_up_cooldown = scale_up_cooldown
        self.scale_down_cooldown = scale_down_cooldown
        self._last_scale_up: float = 0.0
        self._last_scale_down: float = 0.0

    def desired_replicas(self, current_replicas: int,
                         current_cpu_pct: float,
                         spec: DeploymentSpec) -> int:
        ratio = current_cpu_pct / self.target_cpu_utilisation
        desired = math.ceil(current_replicas * ratio)
        desired = max(spec.min_replicas, min(spec.max_replicas, desired))

        now = time.time()
        if desired > current_replicas:
            if (now - self._last_scale_up) < self.scale_up_cooldown:
                return current_replicas
            self._last_scale_up = now
        elif desired < current_replicas:
            if (now - self._last_scale_down) < self.scale_down_cooldown:
                return current_replicas
            self._last_scale_down = now

        return desired

    def scale_event(self, from_replicas: int, to_replicas: int) -> Dict:
        direction = "up" if to_replicas > from_replicas else "down"
        return {
            "direction": direction,
            "from": from_replicas,
            "to": to_replicas,
            "delta": abs(to_replicas - from_replicas),
            "timestamp": time.time(),
        }


class ServiceMeshRouter:
    """
    Weighted traffic routing: stable vs canary, A/B splits,
    header-based routing for AI model versioning.
    """

    def __init__(self):
        self._routes: List[Dict] = []

    def add_route(self, name: str, destination: str,
                  weight: int, headers: Optional[Dict[str, str]] = None) -> None:
        self._routes.append({
            "name": name,
            "destination": destination,
            "weight": weight,
            "headers": headers or {},
        })

    def resolve(self, request_headers: Dict[str, str]) -> Optional[str]:
        """
        Resolve destination for a request.
        Header-match routes win over weight-based routes.
        """
        for route in self._routes:
            if route["headers"]:
                if all(request_headers.get(k) == v
                       for k, v in route["headers"].items()):
                    return route["destination"]

        # Weight-based selection using a deterministic hash of the request
        total_weight = sum(r["weight"] for r in self._routes if not r["headers"])
        if total_weight == 0:
            return None

        trace = request_headers.get("x-trace-id", str(time.time()))
        hash_val = int(trace[-4:], 16) % total_weight if len(trace) >= 4 else 0
        cumulative = 0
        for route in self._routes:
            if route["headers"]:
                continue
            cumulative += route["weight"]
            if hash_val < cumulative:
                return route["destination"]
        return None

    def routes(self) -> List[Dict]:
        return list(self._routes)

    def clear(self) -> None:
        self._routes = []


class DeploymentController:
    """Manages deployments, canary releases, rollbacks, and scaling."""

    def __init__(self):
        self.deployments: Dict[str, DeploymentSpec] = {}
        self.replica_sets: Dict[str, List[ReplicaSet]] = {}
        self.canaries: Dict[str, CanaryRelease] = {}
        self.hpas: Dict[str, HorizontalPodAutoscaler] = {}
        self.router = ServiceMeshRouter()
        self._revision_counter: Dict[str, int] = {}
        self._phases: Dict[str, DeploymentPhase] = {}

    def deploy(self, spec: DeploymentSpec) -> ReplicaSet:
        self.deployments[spec.name] = spec
        rev = self._revision_counter.get(spec.name, 0) + 1
        self._revision_counter[spec.name] = rev
        rs = ReplicaSet(revision=rev, spec=spec)
        self.replica_sets.setdefault(spec.name, []).append(rs)
        self._phases[spec.name] = DeploymentPhase.PROGRESSING
        return rs

    def mark_ready(self, deployment_name: str,
                   ready: int, available: int) -> None:
        rsets = self.replica_sets.get(deployment_name, [])
        if rsets:
            latest = rsets[-1]
            latest.ready_replicas = ready
            latest.available_replicas = available
            if latest.is_ready():
                self._phases[deployment_name] = DeploymentPhase.STABLE
            else:
                self._phases[deployment_name] = DeploymentPhase.PROGRESSING

    def start_canary(self, deployment_name: str,
                     stable_tag: str, canary_tag: str,
                     weight: int = 10) -> CanaryRelease:
        canary = CanaryRelease(
            deployment_name=deployment_name,
            stable_tag=stable_tag,
            canary_tag=canary_tag,
            canary_weight_pct=weight,
        )
        self.canaries[deployment_name] = canary
        self.router.clear()
        self.router.add_route("stable", f"{deployment_name}:{stable_tag}",
                              100 - weight)
        self.router.add_route("canary", f"{deployment_name}:{canary_tag}",
                              weight)
        return canary

    def record_canary_request(self, deployment_name: str,
                              latency_ms: float, success: bool) -> None:
        canary = self.canaries.get(deployment_name)
        if canary:
            canary.canary_requests += 1
            canary.canary_latencies_ms.append(latency_ms)
            if not success:
                canary.canary_errors += 1

    def evaluate_canary(self, deployment_name: str) -> str:
        canary = self.canaries.get(deployment_name)
        if canary is None:
            return "NO_CANARY"
        if canary.should_promote():
            self._phases[deployment_name] = DeploymentPhase.STABLE
            del self.canaries[deployment_name]
            return "PROMOTED"
        if canary.should_rollback():
            self._phases[deployment_name] = DeploymentPhase.ROLLED_BACK
            del self.canaries[deployment_name]
            return "ROLLED_BACK"
        return "OBSERVING"

    def rollback(self, deployment_name: str) -> Optional[ReplicaSet]:
        rsets = self.replica_sets.get(deployment_name, [])
        if len(rsets) < 2:
            return None
        previous = rsets[-2]
        self.deployments[deployment_name] = previous.spec
        self._phases[deployment_name] = DeploymentPhase.ROLLED_BACK
        return previous

    def phase(self, deployment_name: str) -> DeploymentPhase:
        return self._phases.get(deployment_name, DeploymentPhase.PENDING)

    def platform_summary(self) -> Dict:
        stable = sum(1 for p in self._phases.values() if p == DeploymentPhase.STABLE)
        degraded = sum(1 for p in self._phases.values() if p == DeploymentPhase.DEGRADED)
        active_canaries = len(self.canaries)
        return {
            "total_deployments": len(self.deployments),
            "stable": stable,
            "degraded": degraded,
            "active_canaries": active_canaries,
            "healthy": degraded == 0,
        }
