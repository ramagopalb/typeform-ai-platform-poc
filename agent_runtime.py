"""
Agent Runtime Orchestration for AI-Native Platforms
Manages lifecycle of AI agents: scheduling, health monitoring, resource limits,
scaling decisions, circuit breakers, and execution sandboxing.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Callable, Any
import time
import hashlib


class AgentState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    THROTTLED = "throttled"


class AgentPriority(Enum):
    LOW = 1
    NORMAL = 5
    HIGH = 10
    CRITICAL = 20


class CircuitState(Enum):
    CLOSED = "closed"       # normal operation
    OPEN = "open"           # failing — reject requests
    HALF_OPEN = "half_open" # testing recovery


@dataclass
class AgentSpec:
    agent_id: str
    image: str
    cpu_millicores: int = 500
    memory_mb: int = 512
    timeout_seconds: int = 300
    priority: AgentPriority = AgentPriority.NORMAL
    max_retries: int = 3
    env_vars: Dict[str, str] = field(default_factory=dict)
    labels: Dict[str, str] = field(default_factory=dict)

    def resource_score(self) -> float:
        """Normalised resource demand (0–100) for scheduling decisions."""
        cpu_norm = self.cpu_millicores / 4000.0   # up to 4 cores
        mem_norm = self.memory_mb / 16384.0        # up to 16 GB
        return min(100.0, (cpu_norm + mem_norm) * 50)

    def fingerprint(self) -> str:
        raw = f"{self.image}:{self.cpu_millicores}:{self.memory_mb}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


@dataclass
class AgentExecution:
    execution_id: str
    spec: AgentSpec
    state: AgentState = AgentState.PENDING
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    retry_count: int = 0
    error: Optional[str] = None
    result: Optional[Any] = None
    node_id: Optional[str] = None

    def duration_seconds(self) -> Optional[float]:
        if self.started_at is None:
            return None
        end = self.completed_at or time.time()
        return end - self.started_at

    def is_terminal(self) -> bool:
        return self.state in (AgentState.COMPLETED, AgentState.FAILED, AgentState.CANCELLED)

    def is_timed_out(self) -> bool:
        if self.started_at is None:
            return False
        return (time.time() - self.started_at) > self.spec.timeout_seconds

    def can_retry(self) -> bool:
        return self.retry_count < self.spec.max_retries and self.state == AgentState.FAILED


@dataclass
class RuntimeNode:
    node_id: str
    total_cpu_millicores: int = 4000
    total_memory_mb: int = 8192
    used_cpu_millicores: int = 0
    used_memory_mb: int = 0
    region: str = "eu-west-1"
    is_healthy: bool = True

    def available_cpu(self) -> int:
        return self.total_cpu_millicores - self.used_cpu_millicores

    def available_memory(self) -> int:
        return self.total_memory_mb - self.used_memory_mb

    def can_schedule(self, spec: AgentSpec) -> bool:
        return (
            self.is_healthy
            and self.available_cpu() >= spec.cpu_millicores
            and self.available_memory() >= spec.memory_mb
        )

    def utilisation_pct(self) -> float:
        cpu_pct = self.used_cpu_millicores / self.total_cpu_millicores
        mem_pct = self.used_memory_mb / self.total_memory_mb
        return (cpu_pct + mem_pct) / 2.0 * 100.0


class CircuitBreaker:
    """Per-agent-image circuit breaker to prevent cascade failures."""

    def __init__(self, failure_threshold: int = 5,
                 recovery_timeout: float = 60.0,
                 success_threshold: int = 2):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.success_threshold = success_threshold
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[float] = None

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            if (self._last_failure_time and
                    (time.time() - self._last_failure_time) >= self.recovery_timeout):
                self._state = CircuitState.HALF_OPEN
                self._success_count = 0
        return self._state

    def allow_request(self) -> bool:
        return self.state != CircuitState.OPEN

    def record_success(self) -> None:
        if self._state == CircuitState.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.success_threshold:
                self._state = CircuitState.CLOSED
                self._failure_count = 0
        elif self._state == CircuitState.CLOSED:
            self._failure_count = max(0, self._failure_count - 1)

    def record_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.time()
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
        elif self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN

    def reset(self) -> None:
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time = None


class AgentScheduler:
    """Bin-packing scheduler: places agents on least-loaded healthy node."""

    def select_node(self, nodes: List[RuntimeNode], spec: AgentSpec) -> Optional[RuntimeNode]:
        candidates = [n for n in nodes if n.can_schedule(spec)]
        if not candidates:
            return None
        # prefer node with most available resources (lowest utilisation)
        return min(candidates, key=lambda n: n.utilisation_pct())

    def pack_bin(self, nodes: List[RuntimeNode],
                 specs: List[AgentSpec]) -> Dict[str, Optional[str]]:
        """
        Assign each spec to a node, highest-priority specs first.
        Returns mapping of spec.agent_id → node_id (None if unschedulable).
        """
        ordered = sorted(specs, key=lambda s: s.priority.value, reverse=True)
        assignments: Dict[str, Optional[str]] = {}
        node_map = {n.node_id: n for n in nodes}

        for spec in ordered:
            chosen = self.select_node(list(node_map.values()), spec)
            if chosen:
                chosen.used_cpu_millicores += spec.cpu_millicores
                chosen.used_memory_mb += spec.memory_mb
                assignments[spec.agent_id] = chosen.node_id
            else:
                assignments[spec.agent_id] = None
        return assignments


class AgentRuntimeOrchestrator:
    """Top-level runtime: submit, track, retry, and drain agent executions."""

    def __init__(self):
        self.nodes: Dict[str, RuntimeNode] = {}
        self.executions: Dict[str, AgentExecution] = {}
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        self.scheduler = AgentScheduler()
        self._exec_counter = 0

    def _next_exec_id(self) -> str:
        self._exec_counter += 1
        return f"exec-{self._exec_counter:06d}"

    def add_node(self, node: RuntimeNode) -> None:
        self.nodes[node.node_id] = node

    def _circuit_breaker(self, image: str) -> CircuitBreaker:
        if image not in self.circuit_breakers:
            self.circuit_breakers[image] = CircuitBreaker()
        return self.circuit_breakers[image]

    def submit(self, spec: AgentSpec) -> AgentExecution:
        cb = self._circuit_breaker(spec.image)
        exec_id = self._next_exec_id()
        execution = AgentExecution(execution_id=exec_id, spec=spec)

        if not cb.allow_request():
            execution.state = AgentState.FAILED
            execution.error = f"Circuit open for image {spec.image}"
            self.executions[exec_id] = execution
            return execution

        node = self.scheduler.select_node(list(self.nodes.values()), spec)
        if node is None:
            execution.state = AgentState.THROTTLED
            execution.error = "No schedulable node — insufficient resources"
            self.executions[exec_id] = execution
            return execution

        node.used_cpu_millicores += spec.cpu_millicores
        node.used_memory_mb += spec.memory_mb
        execution.state = AgentState.RUNNING
        execution.started_at = time.time()
        execution.node_id = node.node_id
        self.executions[exec_id] = execution
        return execution

    def complete(self, exec_id: str, result: Any = None) -> None:
        exc = self.executions.get(exec_id)
        if exc and exc.state == AgentState.RUNNING:
            exc.state = AgentState.COMPLETED
            exc.completed_at = time.time()
            exc.result = result
            self._release_resources(exc)
            self._circuit_breaker(exc.spec.image).record_success()

    def fail(self, exec_id: str, error: str) -> None:
        exc = self.executions.get(exec_id)
        if exc and exc.state == AgentState.RUNNING:
            exc.state = AgentState.FAILED
            exc.completed_at = time.time()
            exc.error = error
            self._release_resources(exc)
            self._circuit_breaker(exc.spec.image).record_failure()

    def retry(self, exec_id: str) -> Optional[AgentExecution]:
        exc = self.executions.get(exec_id)
        if exc is None or not exc.can_retry():
            return None
        exc.retry_count += 1
        exc.state = AgentState.PENDING
        exc.error = None
        exc.started_at = None
        exc.completed_at = None
        # Re-submit
        return self.submit(exc.spec)

    def cancel(self, exec_id: str) -> bool:
        exc = self.executions.get(exec_id)
        if exc and not exc.is_terminal():
            exc.state = AgentState.CANCELLED
            exc.completed_at = time.time()
            if exc.state == AgentState.RUNNING:
                self._release_resources(exc)
            return True
        return False

    def _release_resources(self, exc: AgentExecution) -> None:
        if exc.node_id and exc.node_id in self.nodes:
            node = self.nodes[exc.node_id]
            node.used_cpu_millicores = max(0, node.used_cpu_millicores - exc.spec.cpu_millicores)
            node.used_memory_mb = max(0, node.used_memory_mb - exc.spec.memory_mb)

    def cluster_health(self) -> Dict:
        total = len(self.nodes)
        healthy = sum(1 for n in self.nodes.values() if n.is_healthy)
        running = sum(1 for e in self.executions.values() if e.state == AgentState.RUNNING)
        failed = sum(1 for e in self.executions.values() if e.state == AgentState.FAILED)
        open_cbs = [img for img, cb in self.circuit_breakers.items()
                    if cb.state == CircuitState.OPEN]
        return {
            "nodes_total": total,
            "nodes_healthy": healthy,
            "executions_running": running,
            "executions_failed": failed,
            "open_circuit_breakers": open_cbs,
            "healthy": healthy == total and not open_cbs,
        }

    def pending_executions(self) -> List[AgentExecution]:
        return [e for e in self.executions.values() if e.state == AgentState.PENDING]

    def timed_out_executions(self) -> List[AgentExecution]:
        return [e for e in self.executions.values()
                if e.state == AgentState.RUNNING and e.is_timed_out()]
