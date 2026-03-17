"""Tests for developer_platform.py — internal developer platform for AI teams."""
import pytest
import time
from developer_platform import (
    ServiceDescriptor, EnvironmentConfig, PolicyRule, DependencyEdge,
    DependencyGraph, GoldenPathScaffolder, ServiceCatalogue,
    ServiceStatus, EnvironmentTier, PolicyEffect, ScaffoldTemplate,
)


# ── ServiceDescriptor ─────────────────────────────────────────────────────────

class TestServiceDescriptor:
    def _svc(self, status=ServiceStatus.ACTIVE, tier=EnvironmentTier.PRODUCTION,
             runbook="https://runbook.example.com", slo=99.9, deps=None):
        return ServiceDescriptor(
            name="ai-agent-runner",
            owner_team="platform",
            service_type="inference",
            description="Runs AI agents",
            status=status,
            tier=tier,
            runbook_url=runbook,
            slo_target_pct=slo,
            dependencies=deps or [],
        )

    def test_production_ready_all_criteria(self):
        svc = self._svc()
        assert svc.is_production_ready()

    def test_not_production_ready_no_runbook(self):
        svc = self._svc(runbook="")
        assert not svc.is_production_ready()

    def test_not_production_ready_low_slo(self):
        svc = self._svc(slo=98.0)
        assert not svc.is_production_ready()

    def test_not_production_ready_deprecated(self):
        svc = self._svc(status=ServiceStatus.DEPRECATED)
        assert not svc.is_production_ready()

    def test_not_production_ready_staging_tier(self):
        svc = self._svc(tier=EnvironmentTier.STAGING)
        assert not svc.is_production_ready()

    def test_dependency_count(self):
        svc = self._svc(deps=["kafka", "postgres", "redis"])
        assert svc.dependency_count() == 3

    def test_fingerprint_consistent(self):
        svc = self._svc()
        assert svc.fingerprint() == svc.fingerprint()

    def test_fingerprint_differs_for_different_versions(self):
        svc1 = ServiceDescriptor("svc", "team", "type", "desc", version="1.0.0")
        svc2 = ServiceDescriptor("svc", "team", "type", "desc", version="2.0.0")
        assert svc1.fingerprint() != svc2.fingerprint()


# ── EnvironmentConfig ─────────────────────────────────────────────────────────

class TestEnvironmentConfig:
    def _env(self, tier=EnvironmentTier.DEV, teardown=None):
        return EnvironmentConfig(
            env_id="env-123",
            name="feature-branch-env",
            tier=tier,
            region="eu-west-1",
            owner_team="platform-eng",
            auto_teardown_hours=teardown,
        )

    def test_ephemeral_when_teardown_set(self):
        env = self._env(teardown=24.0)
        assert env.is_ephemeral()

    def test_not_ephemeral_without_teardown(self):
        env = self._env()
        assert not env.is_ephemeral()

    def test_should_teardown_when_past_age(self):
        env = self._env(teardown=0.0001)
        # Backdate created_at to ensure age > teardown threshold
        env.created_at = time.time() - 1.0
        assert env.should_teardown()

    def test_not_teardown_when_fresh(self):
        env = self._env(teardown=1000.0)
        assert not env.should_teardown()

    def test_idle_hours_increases(self):
        env = self._env()
        env.last_accessed = time.time() - 3600
        assert env.idle_hours() >= 1.0


# ── PolicyRule ────────────────────────────────────────────────────────────────

class TestPolicyRule:
    def _rule(self, condition_key="tier", condition_value="dev",
              effect=PolicyEffect.DENY):
        return PolicyRule(
            rule_id="r1",
            name="No dev in prod",
            description="Deny dev tier in production",
            effect=effect,
            resource_type="environment",
            condition_key=condition_key,
            condition_value=condition_value,
        )

    def test_evaluate_returns_effect_on_match(self):
        rule = self._rule(condition_key="tier", condition_value="dev")
        result = rule.evaluate({"tier": "dev"})
        assert result == PolicyEffect.DENY

    def test_evaluate_returns_none_on_no_match(self):
        rule = self._rule(condition_key="tier", condition_value="dev")
        result = rule.evaluate({"tier": "production"})
        assert result is None

    def test_evaluate_returns_none_missing_key(self):
        rule = self._rule(condition_key="tier")
        result = rule.evaluate({"region": "eu-west-1"})
        assert result is None

    def test_allow_effect(self):
        rule = self._rule(effect=PolicyEffect.ALLOW, condition_value="production")
        result = rule.evaluate({"tier": "production"})
        assert result == PolicyEffect.ALLOW

    def test_warn_effect(self):
        rule = self._rule(effect=PolicyEffect.WARN, condition_value="staging")
        result = rule.evaluate({"tier": "staging"})
        assert result == PolicyEffect.WARN


# ── DependencyGraph ───────────────────────────────────────────────────────────

class TestDependencyGraph:
    def _graph(self):
        g = DependencyGraph()
        # api → gateway → auth
        g.add_dependency("api", "gateway")
        g.add_dependency("api", "auth")
        g.add_dependency("gateway", "auth")
        return g

    def test_dependencies_of(self):
        g = self._graph()
        deps = g.dependencies_of("api")
        assert set(deps) == {"gateway", "auth"}

    def test_dependents_of(self):
        g = self._graph()
        dependents = g.dependents_of("auth")
        assert "api" in dependents
        assert "gateway" in dependents

    def test_fan_in_high_for_shared_service(self):
        g = self._graph()
        assert g.fan_in("auth") >= 2

    def test_fan_out(self):
        g = self._graph()
        assert g.fan_out("api") == 2

    def test_no_cycle_in_dag(self):
        g = self._graph()
        assert not g.has_cycle()

    def test_cycle_detected(self):
        g = DependencyGraph()
        g.add_dependency("a", "b")
        g.add_dependency("b", "c")
        g.add_dependency("c", "a")
        assert g.has_cycle()

    def test_topological_order_dag(self):
        g = self._graph()
        order = g.topological_order()
        # auth must appear before gateway (auth has no deps)
        assert order.index("auth") < order.index("api")

    def test_topological_order_raises_on_cycle(self):
        g = DependencyGraph()
        g.add_dependency("x", "y")
        g.add_dependency("y", "x")
        with pytest.raises(ValueError, match="cycle"):
            g.topological_order()

    def test_critical_services(self):
        g = DependencyGraph()
        # database depended on by 5 services
        for i in range(5):
            g.add_dependency(f"svc-{i}", "database")
        critical = g.critical_services(min_fan_in=3)
        assert "database" in critical

    def test_add_service_without_deps(self):
        g = DependencyGraph()
        g.add_service("standalone-svc")
        assert "standalone-svc" in g._nodes


# ── GoldenPathScaffolder ──────────────────────────────────────────────────────

class TestGoldenPathScaffolder:
    def _scaffolder(self):
        return GoldenPathScaffolder()

    def test_scaffold_returns_files(self):
        s = self._scaffolder()
        result = s.scaffold(ScaffoldTemplate.MICROSERVICE, "my-svc", "platform")
        assert result["file_count"] > 0
        assert "main.go" in result["files"]

    def test_scaffold_includes_service_name(self):
        s = self._scaffolder()
        result = s.scaffold(ScaffoldTemplate.AI_AGENT, "ai-runner", "ai-team")
        assert result["service_name"] == "ai-runner"
        assert result["owner_team"] == "ai-team"

    def test_ai_agent_has_runtime_convention(self):
        s = self._scaffolder()
        result = s.scaffold(ScaffoldTemplate.AI_AGENT, "agent", "team")
        assert "runtime" in result["conventions"]

    def test_inference_service_has_autoscaling(self):
        s = self._scaffolder()
        result = s.scaffold(ScaffoldTemplate.INFERENCE_SERVICE, "infer", "team")
        assert result["conventions"]["autoscaling"] == "keda"

    def test_compliance_check_compliant(self):
        s = self._scaffolder()
        required = s.required_files(ScaffoldTemplate.WORKER)
        result = s.compliance_check(ScaffoldTemplate.WORKER, required)
        assert result["compliant"]

    def test_compliance_check_missing_files(self):
        s = self._scaffolder()
        result = s.compliance_check(ScaffoldTemplate.MICROSERVICE, ["Dockerfile"])
        assert not result["compliant"]
        assert len(result["missing"]) > 0

    def test_all_templates_produce_files(self):
        s = self._scaffolder()
        for tpl in ScaffoldTemplate:
            result = s.scaffold(tpl, "svc", "team")
            assert result["file_count"] > 0


# ── ServiceCatalogue ──────────────────────────────────────────────────────────

class TestServiceCatalogue:
    def _catalogue(self):
        return ServiceCatalogue()

    def _svc(self, name="api-svc", deps=None, ready=True):
        svc = ServiceDescriptor(
            name=name,
            owner_team="platform",
            service_type="api",
            description="API service",
            runbook_url="https://runbook.io" if ready else "",
            slo_target_pct=99.9 if ready else 95.0,
            dependencies=deps or [],
        )
        return svc

    def test_register_service(self):
        cat = self._catalogue()
        cat.register_service(self._svc())
        assert "api-svc" in cat.services

    def test_register_service_adds_to_dep_graph(self):
        cat = self._catalogue()
        cat.register_service(self._svc("api", deps=["db"]))
        assert "api" in cat.dep_graph._nodes

    def test_provision_environment(self):
        cat = self._catalogue()
        env = EnvironmentConfig("e1", "test-env", EnvironmentTier.DEV,
                                "eu-west-1", "team")
        cat.provision_environment(env)
        assert "e1" in cat.environments

    def test_teardown_stale_environments(self):
        cat = self._catalogue()
        env = EnvironmentConfig("e1", "stale", EnvironmentTier.DEV,
                                "eu-west-1", "team",
                                auto_teardown_hours=0.0001)
        cat.provision_environment(env)
        # Backdate created_at to ensure age > teardown threshold
        cat.environments["e1"].created_at = time.time() - 1.0
        removed = cat.teardown_stale_environments()
        assert "e1" in removed
        assert "e1" not in cat.environments

    def test_add_policy_and_evaluate_deny(self):
        cat = self._catalogue()
        rule = PolicyRule("r1", "No debug", "debug in prod", PolicyEffect.DENY,
                          "environment", "debug", "true")
        cat.add_policy(rule)
        results = cat.evaluate_policies("environment", {"debug": "true"})
        assert any(r["effect"] == "deny" for r in results)

    def test_policy_compliant_when_no_deny(self):
        cat = self._catalogue()
        rule = PolicyRule("r1", "Require region", "must have region",
                          PolicyEffect.ALLOW, "service", "region", "eu-west-1")
        cat.add_policy(rule)
        compliant = cat.is_policy_compliant("service", {"region": "eu-west-1"})
        assert compliant

    def test_policy_not_compliant_when_denied(self):
        cat = self._catalogue()
        rule = PolicyRule("r1", "Block experimental in prod",
                          "deny experimental", PolicyEffect.DENY,
                          "service", "status", "experimental")
        cat.add_policy(rule)
        compliant = cat.is_policy_compliant("service", {"status": "experimental"})
        assert not compliant

    def test_scaffold_service(self):
        cat = self._catalogue()
        result = cat.scaffold_service(ScaffoldTemplate.AI_AGENT, "my-agent", "ai-team")
        assert result["file_count"] > 0

    def test_catalogue_health_healthy(self):
        cat = self._catalogue()
        cat.register_service(self._svc())
        health = cat.catalogue_health()
        assert health["healthy"]
        assert health["active_services"] == 1

    def test_catalogue_health_detects_not_ready(self):
        cat = self._catalogue()
        cat.register_service(self._svc(ready=False))
        health = cat.catalogue_health()
        assert "api-svc" in health["not_production_ready"]

    def test_catalogue_health_detects_dep_cycle(self):
        cat = self._catalogue()
        cat.dep_graph.add_dependency("a", "b")
        cat.dep_graph.add_dependency("b", "a")
        health = cat.catalogue_health()
        assert health["dependency_cycle"]

    def test_catalogue_health_critical_services(self):
        cat = self._catalogue()
        for i in range(5):
            cat.dep_graph.add_dependency(f"svc-{i}", "shared-db")
        health = cat.catalogue_health()
        assert "shared-db" in health["critical_services"]
