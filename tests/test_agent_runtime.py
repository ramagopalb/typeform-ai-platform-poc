"""Tests for agent_runtime.py — AgentRuntime orchestration for AI platforms."""
import pytest
import time
from agent_runtime import (
    AgentSpec, AgentExecution, AgentState, AgentPriority,
    RuntimeNode, CircuitBreaker, CircuitState, AgentScheduler,
    AgentRuntimeOrchestrator,
)


# ── AgentSpec ────────────────────────────────────────────────────────────────

class TestAgentSpec:
    def _spec(self, cpu=500, mem=512, priority=AgentPriority.NORMAL):
        return AgentSpec(
            agent_id="agent-1",
            image="registry/my-agent:v1",
            cpu_millicores=cpu,
            memory_mb=mem,
            priority=priority,
        )

    def test_resource_score_zero(self):
        spec = self._spec(cpu=0, mem=0)
        assert spec.resource_score() == 0.0

    def test_resource_score_capped_at_100(self):
        spec = self._spec(cpu=4000, mem=16384)
        assert spec.resource_score() <= 100.0

    def test_resource_score_increases_with_resources(self):
        small = self._spec(cpu=250, mem=256)
        large = self._spec(cpu=2000, mem=4096)
        assert large.resource_score() > small.resource_score()

    def test_fingerprint_consistent(self):
        spec = self._spec()
        assert spec.fingerprint() == spec.fingerprint()

    def test_fingerprint_differs_for_different_images(self):
        s1 = AgentSpec("a", "img:v1")
        s2 = AgentSpec("a", "img:v2")
        assert s1.fingerprint() != s2.fingerprint()

    def test_default_priority(self):
        spec = self._spec()
        assert spec.priority == AgentPriority.NORMAL

    def test_high_priority_value_greater_than_normal(self):
        assert AgentPriority.HIGH.value > AgentPriority.NORMAL.value

    def test_critical_priority_highest(self):
        assert AgentPriority.CRITICAL.value > AgentPriority.HIGH.value


# ── AgentExecution ────────────────────────────────────────────────────────────

class TestAgentExecution:
    def _make(self, state=AgentState.PENDING, retry=0):
        spec = AgentSpec("a1", "img:v1", max_retries=3)
        exec = AgentExecution(execution_id="e1", spec=spec, state=state, retry_count=retry)
        return exec

    def test_is_terminal_completed(self):
        e = self._make(AgentState.COMPLETED)
        assert e.is_terminal()

    def test_is_terminal_failed(self):
        e = self._make(AgentState.FAILED)
        assert e.is_terminal()

    def test_is_terminal_cancelled(self):
        e = self._make(AgentState.CANCELLED)
        assert e.is_terminal()

    def test_not_terminal_running(self):
        e = self._make(AgentState.RUNNING)
        assert not e.is_terminal()

    def test_not_terminal_pending(self):
        e = self._make(AgentState.PENDING)
        assert not e.is_terminal()

    def test_duration_none_when_not_started(self):
        e = self._make()
        assert e.duration_seconds() is None

    def test_duration_after_started(self):
        e = self._make(AgentState.RUNNING)
        e.started_at = time.time() - 5
        dur = e.duration_seconds()
        assert dur is not None
        assert 4.5 <= dur <= 6.0

    def test_can_retry_when_failed_and_under_limit(self):
        e = self._make(AgentState.FAILED, retry=0)
        assert e.can_retry()

    def test_cannot_retry_at_max(self):
        e = self._make(AgentState.FAILED, retry=3)
        assert not e.can_retry()

    def test_cannot_retry_if_not_failed(self):
        e = self._make(AgentState.RUNNING, retry=0)
        assert not e.can_retry()

    def test_timeout_detection(self):
        spec = AgentSpec("a", "img:v1", timeout_seconds=1)
        e = AgentExecution("e1", spec, state=AgentState.RUNNING)
        e.started_at = time.time() - 2
        assert e.is_timed_out()

    def test_not_timed_out_when_pending(self):
        spec = AgentSpec("a", "img:v1", timeout_seconds=1)
        e = AgentExecution("e1", spec, state=AgentState.PENDING)
        assert not e.is_timed_out()


# ── RuntimeNode ──────────────────────────────────────────────────────────────

class TestRuntimeNode:
    def _node(self, cpu=4000, mem=8192, used_cpu=0, used_mem=0):
        return RuntimeNode("node-1", total_cpu_millicores=cpu,
                           total_memory_mb=mem,
                           used_cpu_millicores=used_cpu,
                           used_memory_mb=used_mem)

    def test_available_cpu(self):
        n = self._node(cpu=4000, used_cpu=1000)
        assert n.available_cpu() == 3000

    def test_available_memory(self):
        n = self._node(mem=8192, used_mem=2048)
        assert n.available_memory() == 6144

    def test_can_schedule_enough_resources(self):
        n = self._node()
        spec = AgentSpec("a", "img:v1", cpu_millicores=500, memory_mb=512)
        assert n.can_schedule(spec)

    def test_cannot_schedule_insufficient_cpu(self):
        n = self._node(cpu=4000, used_cpu=3800)
        spec = AgentSpec("a", "img:v1", cpu_millicores=500)
        assert not n.can_schedule(spec)

    def test_cannot_schedule_insufficient_memory(self):
        n = self._node(mem=8192, used_mem=8000)
        spec = AgentSpec("a", "img:v1", memory_mb=512)
        assert not n.can_schedule(spec)

    def test_cannot_schedule_unhealthy_node(self):
        n = self._node()
        n.is_healthy = False
        spec = AgentSpec("a", "img:v1")
        assert not n.can_schedule(spec)

    def test_utilisation_zero_when_empty(self):
        n = self._node()
        assert n.utilisation_pct() == 0.0

    def test_utilisation_100_when_full(self):
        n = self._node(cpu=4000, mem=8192, used_cpu=4000, used_mem=8192)
        assert n.utilisation_pct() == 100.0


# ── CircuitBreaker ────────────────────────────────────────────────────────────

class TestCircuitBreaker:
    def test_starts_closed(self):
        cb = CircuitBreaker(failure_threshold=3)
        assert cb.state == CircuitState.CLOSED

    def test_opens_after_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == CircuitState.OPEN

    def test_open_rejects_requests(self):
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure()
        assert not cb.allow_request()

    def test_closed_allows_requests(self):
        cb = CircuitBreaker()
        assert cb.allow_request()

    def test_success_reduces_failure_count(self):
        cb = CircuitBreaker(failure_threshold=5)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        # After 2 failures and 1 success, still closed (3 threshold not hit)
        assert cb.state == CircuitState.CLOSED

    def test_reset_closes_circuit(self):
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        cb.reset()
        assert cb.state == CircuitState.CLOSED

    def test_half_open_after_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        time.sleep(0.02)
        assert cb.state == CircuitState.HALF_OPEN

    def test_half_open_to_closed_on_success(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01, success_threshold=1)
        cb.record_failure()
        time.sleep(0.02)
        _ = cb.state   # trigger half-open
        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    def test_half_open_reopens_on_failure(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        time.sleep(0.02)
        _ = cb.state
        cb.record_failure()
        assert cb.state == CircuitState.OPEN


# ── AgentScheduler ────────────────────────────────────────────────────────────

class TestAgentScheduler:
    def test_selects_least_loaded_node(self):
        sched = AgentScheduler()
        n1 = RuntimeNode("node-1", 4000, 8192, used_cpu_millicores=3000)
        n2 = RuntimeNode("node-2", 4000, 8192, used_cpu_millicores=500)
        spec = AgentSpec("a", "img:v1", cpu_millicores=100, memory_mb=100)
        chosen = sched.select_node([n1, n2], spec)
        assert chosen.node_id == "node-2"

    def test_returns_none_when_no_capacity(self):
        sched = AgentScheduler()
        n = RuntimeNode("n1", 4000, 8192, used_cpu_millicores=3900)
        spec = AgentSpec("a", "img:v1", cpu_millicores=500)
        assert sched.select_node([n], spec) is None

    def test_pack_bin_assigns_all_schedulable(self):
        sched = AgentScheduler()
        nodes = [RuntimeNode("n1", 8000, 16384), RuntimeNode("n2", 8000, 16384)]
        specs = [
            AgentSpec(f"a{i}", "img:v1", cpu_millicores=200, memory_mb=200)
            for i in range(4)
        ]
        assignments = sched.pack_bin(nodes, specs)
        assert all(v is not None for v in assignments.values())

    def test_pack_bin_priority_order(self):
        sched = AgentScheduler()
        nodes = [RuntimeNode("n1", 500, 1000)]   # tight capacity
        specs = [
            AgentSpec("low", "img:v1", cpu_millicores=400, priority=AgentPriority.LOW),
            AgentSpec("high", "img:v1", cpu_millicores=400, priority=AgentPriority.HIGH),
        ]
        assignments = sched.pack_bin(nodes, specs)
        # High-priority should be scheduled; low may not fit
        assert assignments["high"] is not None


# ── AgentRuntimeOrchestrator ──────────────────────────────────────────────────

class TestAgentRuntimeOrchestrator:
    def _orch(self):
        orch = AgentRuntimeOrchestrator()
        orch.add_node(RuntimeNode("n1", 8000, 16384))
        return orch

    def test_submit_runs_execution(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1")
        exc = orch.submit(spec)
        assert exc.state == AgentState.RUNNING

    def test_submit_throttled_when_no_resources(self):
        orch = AgentRuntimeOrchestrator()   # no nodes
        spec = AgentSpec("a1", "img:v1")
        exc = orch.submit(spec)
        assert exc.state == AgentState.THROTTLED

    def test_complete_transitions_state(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1")
        exc = orch.submit(spec)
        orch.complete(exc.execution_id, result={"output": "done"})
        assert orch.executions[exc.execution_id].state == AgentState.COMPLETED

    def test_fail_transitions_state(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1")
        exc = orch.submit(spec)
        orch.fail(exc.execution_id, "OOM killed")
        assert orch.executions[exc.execution_id].state == AgentState.FAILED

    def test_resources_released_on_complete(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1", cpu_millicores=500, memory_mb=512)
        exc = orch.submit(spec)
        node = orch.nodes["n1"]
        assert node.used_cpu_millicores == 500
        orch.complete(exc.execution_id)
        assert node.used_cpu_millicores == 0

    def test_resources_released_on_fail(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1", cpu_millicores=200, memory_mb=200)
        exc = orch.submit(spec)
        orch.fail(exc.execution_id, "error")
        assert orch.nodes["n1"].used_cpu_millicores == 0

    def test_retry_after_failure(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1", max_retries=2)
        exc = orch.submit(spec)
        orch.fail(exc.execution_id, "transient error")
        new_exc = orch.retry(exc.execution_id)
        assert new_exc is not None
        assert new_exc.state == AgentState.RUNNING

    def test_retry_not_allowed_at_max_retries(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1", max_retries=0)
        exc = orch.submit(spec)
        orch.fail(exc.execution_id, "error")
        result = orch.retry(exc.execution_id)
        assert result is None

    def test_cancel_running_execution(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1")
        exc = orch.submit(spec)
        cancelled = orch.cancel(exc.execution_id)
        assert cancelled

    def test_circuit_opens_after_repeated_failures(self):
        orch = self._orch()
        image = "img:v1"
        for _ in range(5):
            orch.add_node(RuntimeNode(f"n{_+2}", 8000, 16384))
        specs = [AgentSpec(f"a{i}", image, cpu_millicores=100, memory_mb=100)
                 for i in range(6)]
        excs = [orch.submit(s) for s in specs]
        for e in excs:
            if e.state == AgentState.RUNNING:
                orch.fail(e.execution_id, "crash")
        health = orch.cluster_health()
        assert image in health["open_circuit_breakers"]

    def test_circuit_blocked_after_open(self):
        orch = self._orch()
        cb = orch._circuit_breaker("bad-image")
        for _ in range(5):
            cb.record_failure()
        spec = AgentSpec("a1", "bad-image")
        exc = orch.submit(spec)
        assert exc.state == AgentState.FAILED

    def test_timed_out_executions_detected(self):
        orch = self._orch()
        spec = AgentSpec("a1", "img:v1", timeout_seconds=1)
        exc = orch.submit(spec)
        exc.started_at = time.time() - 2
        timed_out = orch.timed_out_executions()
        assert exc in timed_out

    def test_cluster_health_healthy(self):
        orch = self._orch()
        health = orch.cluster_health()
        assert health["healthy"]
        assert health["nodes_healthy"] == 1
