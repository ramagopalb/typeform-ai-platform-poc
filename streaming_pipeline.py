"""
Streaming Pipeline Primitives for AI Workloads
Implements event-driven, high-throughput streaming for Kafka/NATS-style systems:
topics, partitions, consumer groups, dead-letter queues, backpressure, and
windowed aggregations for real-time AI model interactions.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any, Callable, Tuple
import time
import hashlib
import math


class MessageState(Enum):
    PENDING = "pending"
    DELIVERED = "delivered"
    ACKNOWLEDGED = "acknowledged"
    DEAD_LETTERED = "dead_lettered"
    EXPIRED = "expired"


class CompressionCodec(Enum):
    NONE = "none"
    LZ4 = "lz4"
    SNAPPY = "snappy"
    ZSTD = "zstd"


@dataclass
class StreamMessage:
    message_id: str
    topic: str
    partition: int
    payload: Any
    headers: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    retry_count: int = 0
    state: MessageState = MessageState.PENDING
    schema_version: str = "v1"

    def key(self) -> str:
        """Partition routing key — derived from headers or message_id."""
        return self.headers.get("routing_key", self.message_id)

    def age_seconds(self) -> float:
        return time.time() - self.timestamp

    def is_expired(self, ttl_seconds: float) -> bool:
        return self.age_seconds() > ttl_seconds

    def size_bytes(self) -> int:
        return len(str(self.payload).encode("utf-8"))


@dataclass
class StreamTopic:
    name: str
    partition_count: int = 8
    replication_factor: int = 3
    retention_seconds: float = 604800.0   # 7 days
    max_message_bytes: int = 1_048_576    # 1 MB
    compression: CompressionCodec = CompressionCodec.LZ4
    ai_workload: bool = False             # enables lower TTL + DLQ auto-provision

    def partition_for_key(self, key: str) -> int:
        """Consistent hashing to assign a key to a partition."""
        digest = int(hashlib.md5(key.encode()).hexdigest(), 16)
        return digest % self.partition_count

    def effective_retention(self) -> float:
        """AI workloads get shorter retention to limit state accumulation."""
        return self.retention_seconds / 2.0 if self.ai_workload else self.retention_seconds

    def throughput_class(self) -> str:
        if self.partition_count >= 16:
            return "high"
        if self.partition_count >= 8:
            return "medium"
        return "low"


@dataclass
class ConsumerGroup:
    group_id: str
    topic: str
    partition_count: int
    committed_offsets: Dict[int, int] = field(default_factory=dict)
    lag_per_partition: Dict[int, int] = field(default_factory=dict)
    active_consumers: int = 1
    last_heartbeat: float = field(default_factory=time.time)

    def total_lag(self) -> int:
        return sum(self.lag_per_partition.values())

    def max_lag_partition(self) -> Optional[int]:
        if not self.lag_per_partition:
            return None
        return max(self.lag_per_partition, key=lambda p: self.lag_per_partition[p])

    def lag_per_consumer(self) -> float:
        if self.active_consumers == 0:
            return float(self.total_lag())
        return self.total_lag() / self.active_consumers

    def is_stale(self, heartbeat_timeout: float = 30.0) -> bool:
        return (time.time() - self.last_heartbeat) > heartbeat_timeout

    def alert_severity(self, warning_lag: int = 5000, critical_lag: int = 50000) -> str:
        lag = self.total_lag()
        if lag >= critical_lag:
            return "CRITICAL"
        if lag >= warning_lag:
            return "WARNING"
        return "OK"

    def rebalance_needed(self) -> bool:
        """True if partition count doesn't divide evenly across consumers."""
        if self.active_consumers == 0:
            return True
        return self.partition_count % self.active_consumers != 0


@dataclass
class DeadLetterQueue:
    source_topic: str
    dlq_topic: str
    max_retries: int = 3
    backoff_base_ms: int = 1000
    messages: List[StreamMessage] = field(default_factory=list)

    def enqueue(self, message: StreamMessage, reason: str) -> StreamMessage:
        if message.retry_count >= self.max_retries:
            message.state = MessageState.DEAD_LETTERED
            message.headers["dlq_reason"] = reason
            message.headers["max_retries_exceeded"] = "true"
        else:
            next_retry_ms = self.backoff_base_ms * (2 ** message.retry_count)
            message.headers["next_retry_at"] = str(
                int(time.time() * 1000) + next_retry_ms
            )
            message.headers["dlq_reason"] = reason
            message.retry_count += 1
        message.headers["dlq_enqueued_at"] = str(time.time())
        self.messages.append(message)
        return message

    def retryable(self) -> List[StreamMessage]:
        now_ms = int(time.time() * 1000)
        return [
            m for m in self.messages
            if m.state != MessageState.DEAD_LETTERED
            and int(m.headers.get("next_retry_at", 0)) <= now_ms
        ]

    def permanently_dead(self) -> List[StreamMessage]:
        return [m for m in self.messages if m.state == MessageState.DEAD_LETTERED]

    def purge_dead(self) -> int:
        dead = self.permanently_dead()
        for m in dead:
            self.messages.remove(m)
        return len(dead)

    def queue_depth(self) -> int:
        return len(self.messages)


class BackpressureController:
    """
    Credit-based flow control: producers borrow credits, consumers replenish them.
    Prevents fast producers from overwhelming slow AI inference consumers.
    """

    def __init__(self, max_credits: int = 1000, refill_rate: float = 100.0):
        self.max_credits = max_credits
        self.refill_rate = refill_rate   # credits per second
        self._credits = float(max_credits)
        self._last_refill = time.time()
        self._total_borrowed = 0
        self._total_replenished = 0

    def _refill(self) -> None:
        now = time.time()
        elapsed = now - self._last_refill
        refilled = elapsed * self.refill_rate
        self._credits = min(self.max_credits, self._credits + refilled)
        self._last_refill = now

    def try_borrow(self, amount: int = 1) -> bool:
        self._refill()
        if self._credits >= amount:
            self._credits -= amount
            self._total_borrowed += amount
            return True
        return False

    def replenish(self, amount: int = 1) -> None:
        self._credits = min(self.max_credits, self._credits + amount)
        self._total_replenished += amount

    def utilisation_pct(self) -> float:
        self._refill()
        return (1.0 - self._credits / self.max_credits) * 100.0

    def is_throttled(self) -> bool:
        self._refill()
        return self._credits < (self.max_credits * 0.1)


class WindowAggregator:
    """
    Tumbling-window aggregator for streaming AI metrics.
    Collects events within a fixed window and computes statistics on close.
    """

    def __init__(self, window_seconds: float = 60.0):
        self.window_seconds = window_seconds
        self._window_start = time.time()
        self._events: List[float] = []
        self._closed_windows: List[Dict] = []

    def record(self, value: float) -> None:
        now = time.time()
        if (now - self._window_start) >= self.window_seconds:
            self._close_window(now)
        self._events.append(value)

    def _close_window(self, now: float) -> None:
        if self._events:
            sorted_events = sorted(self._events)
            n = len(sorted_events)
            mean = sum(sorted_events) / n
            variance = sum((v - mean) ** 2 for v in sorted_events) / n
            self._closed_windows.append({
                "window_start": self._window_start,
                "window_end": now,
                "count": n,
                "mean": round(mean, 4),
                "min": sorted_events[0],
                "max": sorted_events[-1],
                "p50": sorted_events[n // 2],
                "p95": sorted_events[int(n * 0.95)],
                "p99": sorted_events[int(n * 0.99)],
                "stddev": round(math.sqrt(variance), 4),
            })
        self._events = []
        self._window_start = now

    def current_window_stats(self) -> Dict:
        if not self._events:
            return {"count": 0}
        n = len(self._events)
        mean = sum(self._events) / n
        return {"count": n, "mean": round(mean, 4),
                "min": min(self._events), "max": max(self._events)}

    def closed_windows(self) -> List[Dict]:
        return list(self._closed_windows)

    def flush(self) -> Dict:
        self._close_window(time.time())
        if self._closed_windows:
            return self._closed_windows[-1]
        return {}


class StreamingPipelineManager:
    """Top-level manager for topics, consumer groups, DLQs, and backpressure."""

    def __init__(self):
        self.topics: Dict[str, StreamTopic] = {}
        self.consumer_groups: Dict[str, ConsumerGroup] = {}
        self.dlqs: Dict[str, DeadLetterQueue] = {}
        self.backpressure: Dict[str, BackpressureController] = {}
        self._message_store: Dict[str, List[StreamMessage]] = {}
        self._offset_counters: Dict[str, int] = {}

    def create_topic(self, topic: StreamTopic) -> None:
        self.topics[topic.name] = topic
        self._message_store[topic.name] = []
        self._offset_counters[topic.name] = 0
        self.backpressure[topic.name] = BackpressureController()
        if topic.ai_workload:
            dlq_name = f"{topic.name}.dlq"
            self.dlqs[dlq_name] = DeadLetterQueue(
                source_topic=topic.name,
                dlq_topic=dlq_name
            )

    def publish(self, topic_name: str, payload: Any,
                headers: Optional[Dict[str, str]] = None) -> Optional[StreamMessage]:
        topic = self.topics.get(topic_name)
        if topic is None:
            return None
        bp = self.backpressure[topic_name]
        if not bp.try_borrow():
            return None   # backpressure applied
        offset = self._offset_counters[topic_name]
        self._offset_counters[topic_name] += 1
        msg_id = f"{topic_name}-{offset:010d}"
        key = headers.get("routing_key", msg_id) if headers else msg_id
        partition = topic.partition_for_key(key)
        msg = StreamMessage(
            message_id=msg_id,
            topic=topic_name,
            partition=partition,
            payload=payload,
            headers=headers or {},
        )
        self._message_store[topic_name].append(msg)
        return msg

    def register_consumer_group(self, group: ConsumerGroup) -> None:
        self.consumer_groups[group.group_id] = group

    def acknowledge(self, group_id: str, message: StreamMessage) -> bool:
        group = self.consumer_groups.get(group_id)
        if group is None:
            return False
        group.committed_offsets[message.partition] = (
            group.committed_offsets.get(message.partition, 0) + 1
        )
        message.state = MessageState.ACKNOWLEDGED
        bp = self.backpressure.get(message.topic)
        if bp:
            bp.replenish()
        return True

    def lag_report(self) -> List[Dict]:
        report = []
        for group in self.consumer_groups.values():
            total_lag = group.total_lag()
            severity = group.alert_severity()
            report.append({
                "group_id": group.group_id,
                "topic": group.topic,
                "total_lag": total_lag,
                "lag_per_consumer": round(group.lag_per_consumer(), 1),
                "severity": severity,
                "stale": group.is_stale(),
                "rebalance_needed": group.rebalance_needed(),
            })
        report.sort(key=lambda r: r["total_lag"], reverse=True)
        return report

    def pipeline_health(self) -> Dict:
        throttled = [t for t, bp in self.backpressure.items() if bp.is_throttled()]
        critical_groups = [
            g.group_id for g in self.consumer_groups.values()
            if g.alert_severity() == "CRITICAL"
        ]
        return {
            "topics": len(self.topics),
            "consumer_groups": len(self.consumer_groups),
            "throttled_topics": throttled,
            "critical_lag_groups": critical_groups,
            "healthy": not throttled and not critical_groups,
        }
