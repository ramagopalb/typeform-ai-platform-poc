"""
Internal Developer Platform for AI-Native Engineering Teams
Service catalogue, self-service scaffolding, environment provisioning,
dependency graphs, policy enforcement, and golden-path templates.
Enables engineering teams to ship AI services efficiently and reliably.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any, Set
import time
import hashlib


class ServiceStatus(Enum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    EXPERIMENTAL = "experimental"
    RETIRED = "retired"


class EnvironmentTier(Enum):
    DEV = "dev"
    STAGING = "staging"
    CANARY = "canary"
    PRODUCTION = "production"


class PolicyEffect(Enum):
    ALLOW = "allow"
    DENY = "deny"
    WARN = "warn"


class ScaffoldTemplate(Enum):
    MICROSERVICE = "microservice"
    STREAM_CONSUMER = "stream_consumer"
    AI_AGENT = "ai_agent"
    INFERENCE_SERVICE = "inference_service"
    WORKER = "worker"


@dataclass
class ServiceDescriptor:
    name: str
    owner_team: str
    service_type: str
    description: str
    status: ServiceStatus = ServiceStatus.ACTIVE
    tier: EnvironmentTier = EnvironmentTier.PRODUCTION
    dependencies: List[str] = field(default_factory=list)
    slo_target_pct: float = 99.9
    runbook_url: str = ""
    tags: Dict[str, str] = field(default_factory=dict)
    registered_at: float = field(default_factory=time.time)
    version: str = "1.0.0"

    def is_production_ready(self) -> bool:
        return (
            self.status == ServiceStatus.ACTIVE
            and self.tier == EnvironmentTier.PRODUCTION
            and bool(self.runbook_url)
            and self.slo_target_pct >= 99.0
        )

    def dependency_count(self) -> int:
        return len(self.dependencies)

    def fingerprint(self) -> str:
        raw = f"{self.name}:{self.version}:{self.owner_team}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


@dataclass
class EnvironmentConfig:
    env_id: str
    name: str
    tier: EnvironmentTier
    region: str
    owner_team: str
    services: List[str] = field(default_factory=list)
    config_overrides: Dict[str, str] = field(default_factory=dict)
    auto_teardown_hours: Optional[float] = None
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)

    def is_ephemeral(self) -> bool:
        return self.auto_teardown_hours is not None

    def age_hours(self) -> float:
        return (time.time() - self.created_at) / 3600.0

    def should_teardown(self) -> bool:
        if not self.is_ephemeral():
            return False
        return self.age_hours() >= self.auto_teardown_hours  # type: ignore

    def idle_hours(self) -> float:
        return (time.time() - self.last_accessed) / 3600.0


@dataclass
class PolicyRule:
    rule_id: str
    name: str
    description: str
    effect: PolicyEffect
    resource_type: str         # "service", "environment", "deployment"
    condition_key: str
    condition_value: str
    priority: int = 100        # lower = higher priority

    def evaluate(self, resource_attrs: Dict[str, Any]) -> Optional[PolicyEffect]:
        actual = resource_attrs.get(self.condition_key)
        if actual is None:
            return None
        if str(actual) == self.condition_value:
            return self.effect
        return None


@dataclass
class DependencyEdge:
    source: str
    target: str
    edge_type: str = "runtime"   # "runtime", "build", "optional"
    weight: float = 1.0


class DependencyGraph:
    """
    Directed dependency graph for the service catalogue.
    Detects cycles, computes critical paths, and ranks by fan-in.
    """

    def __init__(self):
        self._edges: List[DependencyEdge] = []
        self._nodes: Set[str] = set()

    def add_service(self, name: str) -> None:
        self._nodes.add(name)

    def add_dependency(self, source: str, target: str,
                       edge_type: str = "runtime") -> None:
        self._nodes.add(source)
        self._nodes.add(target)
        self._edges.append(DependencyEdge(source=source, target=target,
                                          edge_type=edge_type))

    def dependencies_of(self, service: str) -> List[str]:
        return [e.target for e in self._edges if e.source == service]

    def dependents_of(self, service: str) -> List[str]:
        return [e.source for e in self._edges if e.target == service]

    def fan_in(self, service: str) -> int:
        """Number of services that depend on this service."""
        return len(self.dependents_of(service))

    def fan_out(self, service: str) -> int:
        """Number of services this service depends on."""
        return len(self.dependencies_of(service))

    def has_cycle(self) -> bool:
        """DFS-based cycle detection."""
        visited: Set[str] = set()
        in_stack: Set[str] = set()

        def dfs(node: str) -> bool:
            visited.add(node)
            in_stack.add(node)
            for neighbour in self.dependencies_of(node):
                if neighbour not in visited:
                    if dfs(neighbour):
                        return True
                elif neighbour in in_stack:
                    return True
            in_stack.discard(node)
            return False

        for node in self._nodes:
            if node not in visited:
                if dfs(node):
                    return True
        return False

    def topological_order(self) -> List[str]:
        """
        Returns services in topological order (dependencies first).
        Raises ValueError if graph has cycles.
        """
        if self.has_cycle():
            raise ValueError("Dependency graph has cycles — cannot topologically sort")

        in_degree: Dict[str, int] = {n: 0 for n in self._nodes}
        for edge in self._edges:
            in_degree[edge.source] += 1

        queue = [n for n, deg in in_degree.items() if deg == 0]
        result = []
        while queue:
            node = queue.pop(0)
            result.append(node)
            for neighbour in self.dependents_of(node):
                in_degree[neighbour] -= 1
                if in_degree[neighbour] == 0:
                    queue.append(neighbour)
        return result

    def critical_services(self, min_fan_in: int = 3) -> List[str]:
        """Services with high fan-in are critical — many dependents."""
        return [s for s in self._nodes if self.fan_in(s) >= min_fan_in]


class GoldenPathScaffolder:
    """
    Generates opinionated service scaffolds following golden-path conventions.
    Ensures every service has required files, CI config, and SLO definitions.
    """

    def __init__(self):
        self._templates: Dict[ScaffoldTemplate, List[str]] = {
            ScaffoldTemplate.MICROSERVICE: [
                "main.go", "Dockerfile", ".github/workflows/ci.yml",
                "k8s/deployment.yaml", "k8s/service.yaml", "k8s/hpa.yaml",
                "Makefile", "README.md", "go.mod",
            ],
            ScaffoldTemplate.STREAM_CONSUMER: [
                "consumer.py", "requirements.txt", "Dockerfile",
                ".github/workflows/ci.yml", "k8s/deployment.yaml",
                "config/topics.yaml", "README.md",
            ],
            ScaffoldTemplate.AI_AGENT: [
                "agent.py", "runtime_config.yaml", "requirements.txt",
                "Dockerfile", "k8s/deployment.yaml", "k8s/resource_quota.yaml",
                ".github/workflows/ci.yml", "tests/", "README.md",
            ],
            ScaffoldTemplate.INFERENCE_SERVICE: [
                "server.py", "model_loader.py", "schemas.py",
                "requirements.txt", "Dockerfile",
                "k8s/deployment.yaml", "k8s/hpa.yaml",
                ".github/workflows/ci.yml", "tests/", "README.md",
            ],
            ScaffoldTemplate.WORKER: [
                "worker.py", "tasks.py", "requirements.txt", "Dockerfile",
                "k8s/deployment.yaml", ".github/workflows/ci.yml", "README.md",
            ],
        }

    def scaffold(self, template: ScaffoldTemplate,
                 service_name: str, team: str) -> Dict:
        files = self._templates.get(template, [])
        return {
            "service_name": service_name,
            "template": template.value,
            "owner_team": team,
            "files": files,
            "file_count": len(files),
            "generated_at": time.time(),
            "conventions": self._conventions(template),
        }

    def _conventions(self, template: ScaffoldTemplate) -> Dict[str, str]:
        base = {
            "image_registry": "ghcr.io/typeform",
            "k8s_namespace": "services",
            "log_format": "json",
            "health_path": "/healthz",
            "metrics_path": "/metrics",
        }
        if template == ScaffoldTemplate.AI_AGENT:
            base["runtime"] = "agent-runtime-v2"
            base["resource_class"] = "compute-intensive"
        if template == ScaffoldTemplate.INFERENCE_SERVICE:
            base["autoscaling"] = "keda"
            base["gpu_enabled"] = "optional"
        return base

    def required_files(self, template: ScaffoldTemplate) -> List[str]:
        return list(self._templates.get(template, []))

    def compliance_check(self, template: ScaffoldTemplate,
                         present_files: List[str]) -> Dict:
        required = self.required_files(template)
        missing = [f for f in required if f not in present_files]
        return {
            "compliant": len(missing) == 0,
            "total_required": len(required),
            "present": len(required) - len(missing),
            "missing": missing,
        }


class ServiceCatalogue:
    """Central registry for all services, environments, and policies."""

    def __init__(self):
        self.services: Dict[str, ServiceDescriptor] = {}
        self.environments: Dict[str, EnvironmentConfig] = {}
        self.policies: List[PolicyRule] = []
        self.dep_graph = DependencyGraph()
        self.scaffolder = GoldenPathScaffolder()

    def register_service(self, svc: ServiceDescriptor) -> None:
        self.services[svc.name] = svc
        self.dep_graph.add_service(svc.name)
        for dep in svc.dependencies:
            self.dep_graph.add_dependency(svc.name, dep)

    def provision_environment(self, config: EnvironmentConfig) -> EnvironmentConfig:
        self.environments[config.env_id] = config
        return config

    def teardown_stale_environments(self) -> List[str]:
        stale = [env_id for env_id, env in self.environments.items()
                 if env.should_teardown()]
        for env_id in stale:
            del self.environments[env_id]
        return stale

    def add_policy(self, rule: PolicyRule) -> None:
        self.policies.append(rule)
        self.policies.sort(key=lambda r: r.priority)

    def evaluate_policies(self, resource_type: str,
                           resource_attrs: Dict[str, Any]) -> List[Dict]:
        results = []
        for rule in self.policies:
            if rule.resource_type != resource_type:
                continue
            effect = rule.evaluate(resource_attrs)
            if effect is not None:
                results.append({
                    "rule_id": rule.rule_id,
                    "name": rule.name,
                    "effect": effect.value,
                })
        return results

    def is_policy_compliant(self, resource_type: str,
                             resource_attrs: Dict[str, Any]) -> bool:
        results = self.evaluate_policies(resource_type, resource_attrs)
        return not any(r["effect"] == "deny" for r in results)

    def scaffold_service(self, template: ScaffoldTemplate,
                         service_name: str, team: str) -> Dict:
        return self.scaffolder.scaffold(template, service_name, team)

    def catalogue_health(self) -> Dict:
        active = sum(1 for s in self.services.values()
                     if s.status == ServiceStatus.ACTIVE)
        not_ready = [s.name for s in self.services.values()
                     if s.status == ServiceStatus.ACTIVE
                     and not s.is_production_ready()]
        stale_envs = [env_id for env_id, env in self.environments.items()
                      if env.idle_hours() > 24 and env.is_ephemeral()]
        has_cycle = self.dep_graph.has_cycle()
        critical = self.dep_graph.critical_services()
        return {
            "total_services": len(self.services),
            "active_services": active,
            "not_production_ready": not_ready,
            "total_environments": len(self.environments),
            "stale_environments": stale_envs,
            "dependency_cycle": has_cycle,
            "critical_services": critical,
            "healthy": not not_ready and not has_cycle,
        }
