"""Tests for deployment_platform.py — deployment platform for AI-native services."""
import pytest
import time
from deployment_platform import (
    ContainerSpec, DeploymentSpec, ReplicaSet, CanaryRelease,
    HorizontalPodAutoscaler, ServiceMeshRouter, DeploymentController,
    RolloutStrategy, DeploymentPhase, ServiceType,
)


# ── ContainerSpec ─────────────────────────────────────────────────────────────

class TestContainerSpec:
    def _spec(self, cpu_req=250, cpu_lim=1000, mem_req=256, mem_lim=1024):
        return ContainerSpec(
            image="registry/svc", tag="v1.2.0",
            cpu_request_m=cpu_req, cpu_limit_m=cpu_lim,
            memory_request_mb=mem_req, memory_limit_mb=mem_lim,
        )

    def test_image_ref(self):
        s = self._spec()
        assert s.image_ref() == "registry/svc:v1.2.0"

    def test_resource_ratio_1_when_equal(self):
        s = self._spec(cpu_req=1000, cpu_lim=1000, mem_req=512, mem_lim=512)
        assert s.resource_ratio() == pytest.approx(1.0)

    def test_resource_ratio_below_1_when_limited(self):
        s = self._spec(cpu_req=250, cpu_lim=1000, mem_req=256, mem_lim=1024)
        assert s.resource_ratio() < 1.0

    def test_resource_ratio_positive(self):
        s = self._spec()
        assert s.resource_ratio() > 0.0


# ── DeploymentSpec ────────────────────────────────────────────────────────────

class TestDeploymentSpec:
    def _spec(self, replicas=2, min_r=1, max_r=10):
        container = ContainerSpec("svc", "v1")
        return DeploymentSpec(
            name="ai-svc", namespace="services",
            service_type=ServiceType.INFERENCE,
            container=container,
            replicas=replicas, min_replicas=min_r, max_replicas=max_r,
        )

    def test_is_ha_with_2_replicas(self):
        assert self._spec(replicas=2, min_r=2).is_ha()

    def test_not_ha_single_replica(self):
        assert not self._spec(replicas=1, min_r=1).is_ha()

    def test_scale_headroom(self):
        spec = self._spec(replicas=3, max_r=10)
        assert spec.scale_headroom() == 7

    def test_default_strategy_rolling(self):
        spec = self._spec()
        assert spec.strategy == RolloutStrategy.ROLLING


# ── ReplicaSet ────────────────────────────────────────────────────────────────

class TestReplicaSet:
    def _rs(self, desired=3, ready=3, available=3):
        container = ContainerSpec("svc", "v1")
        spec = DeploymentSpec("svc", "ns", ServiceType.WORKER,
                              container, replicas=desired)
        return ReplicaSet(revision=1, spec=spec,
                          ready_replicas=ready, available_replicas=available)

    def test_is_ready_all_ready(self):
        assert self._rs(desired=3, ready=3).is_ready()

    def test_not_ready_partial(self):
        assert not self._rs(desired=3, ready=2).is_ready()

    def test_availability_pct_full(self):
        rs = self._rs(desired=4, available=4)
        assert rs.availability_pct() == 100.0

    def test_availability_pct_partial(self):
        rs = self._rs(desired=4, available=2)
        assert rs.availability_pct() == 50.0

    def test_availability_100_when_no_replicas_desired(self):
        rs = self._rs(desired=0, ready=0, available=0)
        assert rs.availability_pct() == 100.0


# ── CanaryRelease ─────────────────────────────────────────────────────────────

class TestCanaryRelease:
    def _canary(self, requests=0, errors=0, latencies=None):
        c = CanaryRelease(
            deployment_name="ai-svc",
            stable_tag="v1",
            canary_tag="v2",
            success_rate_threshold=0.99,
            latency_p99_ms_threshold=500.0,
            observation_window_seconds=0.0,   # no time gate in tests
        )
        c.canary_requests = requests
        c.canary_errors = errors
        c.canary_latencies_ms = latencies or []
        return c

    def test_error_rate_zero_no_requests(self):
        c = self._canary()
        assert c.error_rate() == 0.0

    def test_error_rate_calculated(self):
        c = self._canary(requests=100, errors=5)
        assert c.error_rate() == pytest.approx(0.05)

    def test_success_rate(self):
        c = self._canary(requests=100, errors=1)
        assert c.success_rate() == pytest.approx(0.99)

    def test_p99_latency_none_when_empty(self):
        c = self._canary()
        assert c.p99_latency_ms() is None

    def test_p99_latency_calculated(self):
        lats = list(range(1, 101))   # 1..100 ms
        c = self._canary(latencies=lats)
        p99 = c.p99_latency_ms()
        assert p99 is not None
        assert p99 >= 99

    def test_should_promote_high_success_low_latency(self):
        lats = [10.0] * 200
        c = self._canary(requests=200, errors=0, latencies=lats)
        assert c.should_promote()

    def test_should_not_promote_low_requests(self):
        c = self._canary(requests=50, errors=0, latencies=[10.0] * 50)
        assert not c.should_promote()

    def test_should_rollback_high_error_rate(self):
        c = self._canary(requests=100, errors=10)
        assert c.should_rollback()

    def test_no_rollback_with_few_requests(self):
        c = self._canary(requests=5, errors=1)
        assert not c.should_rollback()


# ── HorizontalPodAutoscaler ───────────────────────────────────────────────────

class TestHPA:
    def _spec(self, replicas=3):
        container = ContainerSpec("svc", "v1")
        return DeploymentSpec("svc", "ns", ServiceType.INFERENCE,
                              container, replicas=replicas,
                              min_replicas=1, max_replicas=20)

    def test_scale_up_when_cpu_high(self):
        hpa = HorizontalPodAutoscaler(target_cpu_utilisation=70.0,
                                       scale_up_cooldown=0.0)
        spec = self._spec(replicas=3)
        desired = hpa.desired_replicas(3, 140.0, spec)
        assert desired > 3

    def test_scale_down_when_cpu_low(self):
        hpa = HorizontalPodAutoscaler(target_cpu_utilisation=70.0,
                                       scale_down_cooldown=0.0)
        spec = self._spec(replicas=10)
        desired = hpa.desired_replicas(10, 10.0, spec)
        assert desired < 10

    def test_respects_min_replicas(self):
        hpa = HorizontalPodAutoscaler(target_cpu_utilisation=70.0,
                                       scale_down_cooldown=0.0)
        spec = self._spec(replicas=5)
        desired = hpa.desired_replicas(5, 1.0, spec)
        assert desired >= spec.min_replicas

    def test_respects_max_replicas(self):
        hpa = HorizontalPodAutoscaler(target_cpu_utilisation=70.0,
                                       scale_up_cooldown=0.0)
        spec = self._spec(replicas=19)
        desired = hpa.desired_replicas(19, 700.0, spec)
        assert desired <= spec.max_replicas

    def test_scale_event_direction_up(self):
        hpa = HorizontalPodAutoscaler()
        event = hpa.scale_event(from_replicas=3, to_replicas=6)
        assert event["direction"] == "up"
        assert event["delta"] == 3

    def test_scale_event_direction_down(self):
        hpa = HorizontalPodAutoscaler()
        event = hpa.scale_event(from_replicas=6, to_replicas=3)
        assert event["direction"] == "down"


# ── ServiceMeshRouter ─────────────────────────────────────────────────────────

class TestServiceMeshRouter:
    def test_header_based_routing(self):
        router = ServiceMeshRouter()
        router.add_route("canary", "svc:v2", weight=0,
                         headers={"x-version": "v2"})
        router.add_route("stable", "svc:v1", weight=100)
        dest = router.resolve({"x-version": "v2"})
        assert dest == "svc:v2"

    def test_weight_based_routing_returns_destination(self):
        router = ServiceMeshRouter()
        router.add_route("stable", "svc:v1", weight=90)
        router.add_route("canary", "svc:v2", weight=10)
        # Just verify it returns one of the two destinations
        dest = router.resolve({"x-trace-id": "abcd1234"})
        assert dest in ("svc:v1", "svc:v2")

    def test_returns_none_when_no_routes(self):
        router = ServiceMeshRouter()
        assert router.resolve({}) is None

    def test_clear_removes_all_routes(self):
        router = ServiceMeshRouter()
        router.add_route("r1", "d1", weight=100)
        router.clear()
        assert router.routes() == []


# ── DeploymentController ──────────────────────────────────────────────────────

class TestDeploymentController:
    def _ctrl(self):
        return DeploymentController()

    def _spec(self, name="ai-svc", replicas=2):
        container = ContainerSpec("svc", "v1")
        return DeploymentSpec(name, "ns", ServiceType.INFERENCE,
                              container, replicas=replicas)

    def test_deploy_creates_replica_set(self):
        ctrl = self._ctrl()
        spec = self._spec()
        rs = ctrl.deploy(spec)
        assert rs.revision == 1
        assert rs.spec.name == "ai-svc"

    def test_deploy_phase_progressing(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec())
        assert ctrl.phase("ai-svc") == DeploymentPhase.PROGRESSING

    def test_mark_ready_sets_stable(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec(replicas=2))
        ctrl.mark_ready("ai-svc", ready=2, available=2)
        assert ctrl.phase("ai-svc") == DeploymentPhase.STABLE

    def test_mark_partial_stays_progressing(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec(replicas=3))
        ctrl.mark_ready("ai-svc", ready=1, available=1)
        assert ctrl.phase("ai-svc") == DeploymentPhase.PROGRESSING

    def test_rollback_returns_previous_rs(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec(replicas=2))
        ctrl.deploy(self._spec(replicas=4))
        prev = ctrl.rollback("ai-svc")
        assert prev is not None
        assert prev.revision == 1

    def test_rollback_none_when_only_one_version(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec())
        assert ctrl.rollback("ai-svc") is None

    def test_canary_starts_correctly(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec())
        canary = ctrl.start_canary("ai-svc", "v1", "v2", weight=10)
        assert canary.canary_tag == "v2"
        assert canary.stable_tag == "v1"

    def test_canary_promotes_on_success(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec())
        ctrl.start_canary("ai-svc", "v1", "v2",
                          weight=10)
        canary = ctrl.canaries["ai-svc"]
        canary.observation_window_seconds = 0.0
        canary.canary_requests = 200
        canary.canary_errors = 0
        canary.canary_latencies_ms = [10.0] * 200
        result = ctrl.evaluate_canary("ai-svc")
        assert result == "PROMOTED"

    def test_canary_rolls_back_on_high_errors(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec())
        ctrl.start_canary("ai-svc", "v1", "v2")
        canary = ctrl.canaries["ai-svc"]
        canary.canary_requests = 100
        canary.canary_errors = 20
        result = ctrl.evaluate_canary("ai-svc")
        assert result == "ROLLED_BACK"

    def test_evaluate_canary_no_canary(self):
        ctrl = self._ctrl()
        ctrl.deploy(self._spec())
        result = ctrl.evaluate_canary("ai-svc")
        assert result == "NO_CANARY"

    def test_platform_summary(self):
        ctrl = self._ctrl()
        spec = self._spec()
        ctrl.deploy(spec)
        ctrl.mark_ready("ai-svc", ready=2, available=2)
        summary = ctrl.platform_summary()
        assert summary["stable"] == 1
        assert summary["healthy"]
