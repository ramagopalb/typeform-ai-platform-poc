# Typeform AI Platform POC

A proof-of-concept demonstrating platform engineering primitives for AI-native infrastructure — the core systems that power agent runtimes, streaming pipelines, Kubernetes deployments, observability, and internal developer tooling at scale.

## Context

Built as a technical portfolio piece for the **Platform Engineer** role at Typeform. Typeform is evolving into an AI-native platform where intelligent agents, real-time streaming systems, and large-scale model workflows power the next generation of customer interactions. This POC implements the foundational infrastructure layer required to support those workloads.

## Modules

### 1. `agent_runtime.py` — Agent Runtime Orchestration
Manages the lifecycle of AI agents: scheduling, health monitoring, resource limits, circuit breakers, and execution sandboxing.

- **`AgentSpec`** — CPU/memory resource definitions, priority levels, image fingerprinting
- **`AgentExecution`** — State machine: PENDING → RUNNING → COMPLETED/FAILED/CANCELLED
- **`RuntimeNode`** — Compute node with resource tracking and availability checks
- **`CircuitBreaker`** — Per-image circuit breaker (CLOSED → OPEN → HALF_OPEN) to prevent cascade failures
- **`AgentScheduler`** — Bin-packing scheduler: places agents on least-loaded healthy node, respects priority
- **`AgentRuntimeOrchestrator`** — Top-level runtime: submit, complete, fail, retry, cancel executions with automatic resource release

### 2. `streaming_pipeline.py` — Streaming Pipeline Primitives
Event-driven, high-throughput streaming for AI workloads (Kafka/NATS-style).

- **`StreamTopic`** — Partition count, replication, TTL, AI-workload flag with auto-DLQ provisioning
- **`ConsumerGroup`** — Lag tracking, rebalance detection, staleness checks, per-partition offset commits
- **`DeadLetterQueue`** — Exponential backoff retry, max-retry dead-lettering, purge operations
- **`BackpressureController`** — Credit-based flow control: producers borrow credits, consumers replenish them
- **`WindowAggregator`** — Tumbling-window p50/p95/p99 statistics for streaming AI metrics
- **`StreamingPipelineManager`** — Full pipeline: topic creation, publish, acknowledge, lag reports, health checks

### 3. `deployment_platform.py` — Kubernetes Deployment Platform
Abstracts container orchestration: rollouts, canary releases, autoscaling, and service mesh routing.

- **`DeploymentSpec`** — Resource requests/limits, HA configuration, rollout strategy, replica bounds
- **`CanaryRelease`** — Success-rate and p99-latency gated promotion/rollback with configurable observation windows
- **`HorizontalPodAutoscaler`** — Replica recommendations from CPU utilisation with scale-up/down cooldowns
- **`ServiceMeshRouter`** — Weighted traffic splits with header-based routing override for model versioning
- **`DeploymentController`** — Full controller: deploy, canary, rollback, scale events, platform health summary

### 4. `observability.py` — Observability Platform
OpenTelemetry-compatible: distributed tracing, metrics, SLOs, alert rules, and anomaly detection.

- **`TraceSpan` / `Trace`** — Distributed trace with parent-child spans, error propagation, service maps
- **`MetricSeries`** — Counter/gauge/histogram with rolling percentiles (p50/p95/p99), rate, stddev
- **`SLO`** — Availability tracking, error budget calculation, burn rate, HEALTHY/AT_RISK/BURNING/BREACHED states
- **`AlertRule`** — Threshold-based alerts (gt/lt/gte/lte) with state transitions and firing duration
- **`AnomalyDetector`** — Rolling z-score detection for AI metric spikes with configurable window and threshold
- **`ObservabilityPlatform`** — Unified: traces, metrics, SLO summary, firing alerts, anomaly integration

### 5. `developer_platform.py` — Internal Developer Platform
Service catalogue, environment provisioning, policy engine, dependency graphs, and golden-path scaffolding.

- **`ServiceDescriptor`** — Service registry: owner, SLO target, runbook, production-readiness gate
- **`EnvironmentConfig`** — Ephemeral environment management with auto-teardown and idle detection
- **`PolicyRule`** — ALLOW/DENY/WARN policy evaluation for services and environments
- **`DependencyGraph`** — Directed graph: cycle detection, topological ordering, fan-in/fan-out analysis, critical service identification
- **`GoldenPathScaffolder`** — Template-driven service scaffolding (microservice, AI agent, inference service, stream consumer, worker) with compliance checking
- **`ServiceCatalogue`** — Top-level registry: service registration, environment provisioning, policy enforcement, dependency health

## Running Tests

```bash
# Install dependencies
pip install pytest pytest-cov

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=. --cov-report=term-missing
```

## Architecture Decisions

- **No external dependencies** — all modules use Python stdlib only, no cloud SDK calls. This ensures the POC is self-contained and runnable offline.
- **Deterministic algorithms** — partition hashing (MD5), bin-packing, and topological sort produce consistent, testable results.
- **State machines** — agents, executions, canary releases, and circuit breakers all use explicit state enums to make transitions auditable.
- **Composable primitives** — each module exposes a top-level manager class that composes lower-level building blocks, mirroring how platform teams build layered infrastructure.

## Tech Stack Alignment

| JD Requirement | Module Implementation |
|---|---|
| Agent runtimes and model-powered services | `agent_runtime.py` — full lifecycle orchestration |
| Streaming pipelines for high-throughput AI | `streaming_pipeline.py` — Kafka/NATS primitives |
| Scalable deployment platforms | `deployment_platform.py` — canary, HPA, mesh routing |
| Observability and operational excellence | `observability.py` — OTel traces, SLOs, anomaly detection |
| Internal developer platforms | `developer_platform.py` — catalogue, golden paths, policies |
| Kubernetes, Go-style distributed systems | Scheduler, controller, circuit breaker patterns throughout |
