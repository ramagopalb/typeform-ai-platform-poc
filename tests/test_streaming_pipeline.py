"""Tests for streaming_pipeline.py — streaming primitives for AI workloads."""
import pytest
import time
from streaming_pipeline import (
    StreamMessage, StreamTopic, ConsumerGroup, DeadLetterQueue,
    BackpressureController, WindowAggregator, StreamingPipelineManager,
    MessageState, CompressionCodec,
)


# ── StreamMessage ─────────────────────────────────────────────────────────────

class TestStreamMessage:
    def _msg(self, topic="test-topic", partition=0, payload="data"):
        return StreamMessage("msg-001", topic, partition, payload)

    def test_key_uses_routing_header(self):
        msg = self._msg()
        msg.headers["routing_key"] = "custom-key"
        assert msg.key() == "custom-key"

    def test_key_falls_back_to_message_id(self):
        msg = self._msg()
        assert msg.key() == "msg-001"

    def test_age_increases_over_time(self):
        msg = self._msg()
        msg.timestamp = time.time() - 5
        assert msg.age_seconds() >= 5.0

    def test_expired_when_past_ttl(self):
        msg = self._msg()
        msg.timestamp = time.time() - 100
        assert msg.is_expired(ttl_seconds=60)

    def test_not_expired_within_ttl(self):
        msg = self._msg()
        assert not msg.is_expired(ttl_seconds=60)

    def test_size_bytes_non_zero(self):
        msg = self._msg(payload="hello world")
        assert msg.size_bytes() > 0

    def test_initial_state_pending(self):
        msg = self._msg()
        assert msg.state == MessageState.PENDING


# ── StreamTopic ───────────────────────────────────────────────────────────────

class TestStreamTopic:
    def test_partition_for_key_consistent(self):
        topic = StreamTopic("events", partition_count=8)
        key = "user-123"
        assert topic.partition_for_key(key) == topic.partition_for_key(key)

    def test_partition_within_range(self):
        topic = StreamTopic("events", partition_count=8)
        for key in ["a", "b", "c", "user-1", "order-99"]:
            p = topic.partition_for_key(key)
            assert 0 <= p < 8

    def test_effective_retention_halved_for_ai(self):
        topic = StreamTopic("ai-events", retention_seconds=604800, ai_workload=True)
        assert topic.effective_retention() == 604800 / 2.0

    def test_effective_retention_unchanged_normal(self):
        topic = StreamTopic("events", retention_seconds=604800)
        assert topic.effective_retention() == 604800

    def test_throughput_class_high(self):
        topic = StreamTopic("t", partition_count=16)
        assert topic.throughput_class() == "high"

    def test_throughput_class_medium(self):
        topic = StreamTopic("t", partition_count=8)
        assert topic.throughput_class() == "medium"

    def test_throughput_class_low(self):
        topic = StreamTopic("t", partition_count=4)
        assert topic.throughput_class() == "low"

    def test_default_compression_lz4(self):
        topic = StreamTopic("t")
        assert topic.compression == CompressionCodec.LZ4


# ── ConsumerGroup ─────────────────────────────────────────────────────────────

class TestConsumerGroup:
    def _group(self, lag=0, consumers=2, partitions=4):
        cg = ConsumerGroup("grp-1", "events", partition_count=partitions,
                           active_consumers=consumers)
        cg.lag_per_partition = {i: lag for i in range(partitions)}
        return cg

    def test_total_lag_summed(self):
        cg = self._group(lag=1000, partitions=4)
        assert cg.total_lag() == 4000

    def test_lag_per_consumer(self):
        cg = self._group(lag=1000, partitions=4, consumers=2)
        assert cg.lag_per_consumer() == 2000.0

    def test_lag_per_consumer_no_consumers(self):
        cg = self._group(lag=500, consumers=0)
        assert cg.lag_per_consumer() == 2000.0  # 4 partitions * 500

    def test_alert_severity_ok(self):
        cg = self._group(lag=100)
        assert cg.alert_severity() == "OK"

    def test_alert_severity_warning(self):
        cg = self._group(lag=2000, partitions=1)
        cg.lag_per_partition = {0: 6000}
        assert cg.alert_severity() == "WARNING"

    def test_alert_severity_critical(self):
        cg = self._group(lag=0, partitions=1)
        cg.lag_per_partition = {0: 60000}
        assert cg.alert_severity() == "CRITICAL"

    def test_max_lag_partition(self):
        cg = self._group(lag=0, partitions=4)
        cg.lag_per_partition = {0: 100, 1: 5000, 2: 200, 3: 50}
        assert cg.max_lag_partition() == 1

    def test_stale_detection(self):
        cg = self._group()
        cg.last_heartbeat = time.time() - 60
        assert cg.is_stale(heartbeat_timeout=30)

    def test_not_stale_fresh(self):
        cg = self._group()
        assert not cg.is_stale()

    def test_rebalance_needed_uneven(self):
        cg = self._group(partitions=3, consumers=2)
        assert cg.rebalance_needed()

    def test_rebalance_not_needed_even(self):
        cg = self._group(partitions=4, consumers=2)
        assert not cg.rebalance_needed()


# ── DeadLetterQueue ───────────────────────────────────────────────────────────

class TestDeadLetterQueue:
    def _dlq(self, max_retries=3):
        return DeadLetterQueue("events", "events.dlq", max_retries=max_retries)

    def _msg(self, retry=0):
        m = StreamMessage("m1", "events", 0, {"data": "test"})
        m.retry_count = retry
        return m

    def test_enqueue_increments_retry(self):
        dlq = self._dlq()
        msg = self._msg(retry=0)
        dlq.enqueue(msg, "parse error")
        assert msg.retry_count == 1

    def test_enqueue_marks_dead_at_max_retries(self):
        dlq = self._dlq(max_retries=2)
        msg = self._msg(retry=2)
        dlq.enqueue(msg, "irreversible")
        assert msg.state == MessageState.DEAD_LETTERED

    def test_queue_depth(self):
        dlq = self._dlq()
        for i in range(3):
            m = StreamMessage(f"m{i}", "events", 0, "data")
            dlq.enqueue(m, "reason")
        assert dlq.queue_depth() == 3

    def test_permanently_dead_only_dlq_state(self):
        dlq = self._dlq(max_retries=0)
        m = self._msg(retry=0)
        dlq.enqueue(m, "fatal")
        dead = dlq.permanently_dead()
        assert len(dead) == 1

    def test_purge_dead_removes_messages(self):
        dlq = self._dlq(max_retries=0)
        m = self._msg(retry=0)
        dlq.enqueue(m, "fatal")
        removed = dlq.purge_dead()
        assert removed == 1
        assert dlq.queue_depth() == 0

    def test_sets_next_retry_header(self):
        dlq = self._dlq()
        m = self._msg(retry=0)
        dlq.enqueue(m, "transient")
        assert "next_retry_at" in m.headers

    def test_retryable_after_backoff(self):
        dlq = self._dlq()
        m = self._msg(retry=0)
        dlq.enqueue(m, "transient")
        # Force past the retry time
        m.headers["next_retry_at"] = "0"
        assert len(dlq.retryable()) == 1


# ── BackpressureController ────────────────────────────────────────────────────

class TestBackpressureController:
    def test_borrow_succeeds_when_credits_available(self):
        bp = BackpressureController(max_credits=100, refill_rate=0)
        assert bp.try_borrow(10)

    def test_borrow_fails_when_no_credits(self):
        bp = BackpressureController(max_credits=5, refill_rate=0)
        bp.try_borrow(5)
        assert not bp.try_borrow(1)

    def test_replenish_restores_credits(self):
        bp = BackpressureController(max_credits=10, refill_rate=0)
        bp.try_borrow(10)
        bp.replenish(5)
        assert bp.try_borrow(5)

    def test_utilisation_zero_when_full_credits(self):
        bp = BackpressureController(max_credits=100, refill_rate=0)
        assert bp.utilisation_pct() == 0.0

    def test_utilisation_100_when_empty(self):
        bp = BackpressureController(max_credits=10, refill_rate=0)
        bp.try_borrow(10)
        assert bp.utilisation_pct() == pytest.approx(100.0, abs=1.0)

    def test_throttled_when_low_credits(self):
        bp = BackpressureController(max_credits=100, refill_rate=0)
        bp.try_borrow(95)
        assert bp.is_throttled()

    def test_not_throttled_when_ample_credits(self):
        bp = BackpressureController(max_credits=100, refill_rate=0)
        assert not bp.is_throttled()


# ── WindowAggregator ──────────────────────────────────────────────────────────

class TestWindowAggregator:
    def test_current_window_empty(self):
        w = WindowAggregator(window_seconds=60)
        stats = w.current_window_stats()
        assert stats["count"] == 0

    def test_records_accumulate(self):
        w = WindowAggregator(window_seconds=60)
        for v in [1.0, 2.0, 3.0]:
            w.record(v)
        stats = w.current_window_stats()
        assert stats["count"] == 3
        assert stats["mean"] == pytest.approx(2.0)

    def test_flush_produces_stats(self):
        w = WindowAggregator(window_seconds=60)
        for v in [10.0, 20.0, 30.0]:
            w.record(v)
        result = w.flush()
        assert result["count"] == 3
        assert "p95" in result
        assert "p99" in result

    def test_flush_clears_events(self):
        w = WindowAggregator(window_seconds=60)
        w.record(5.0)
        w.flush()
        assert w.current_window_stats()["count"] == 0

    def test_closed_windows_accumulate(self):
        w = WindowAggregator(window_seconds=60)
        w.record(1.0)
        w.flush()
        w.record(2.0)
        w.flush()
        assert len(w.closed_windows()) == 2


# ── StreamingPipelineManager ──────────────────────────────────────────────────

class TestStreamingPipelineManager:
    def _mgr(self):
        mgr = StreamingPipelineManager()
        mgr.create_topic(StreamTopic("events", partition_count=4))
        return mgr

    def test_create_topic_registers(self):
        mgr = StreamingPipelineManager()
        mgr.create_topic(StreamTopic("t1"))
        assert "t1" in mgr.topics

    def test_create_ai_topic_auto_provisions_dlq(self):
        mgr = StreamingPipelineManager()
        mgr.create_topic(StreamTopic("ai-events", ai_workload=True))
        assert "ai-events.dlq" in mgr.dlqs

    def test_publish_returns_message(self):
        mgr = self._mgr()
        msg = mgr.publish("events", {"user": "u1"})
        assert msg is not None
        assert msg.topic == "events"

    def test_publish_returns_none_for_unknown_topic(self):
        mgr = self._mgr()
        msg = mgr.publish("nonexistent", "data")
        assert msg is None

    def test_publish_assigns_partition(self):
        mgr = self._mgr()
        msg = mgr.publish("events", "data", headers={"routing_key": "key-1"})
        assert 0 <= msg.partition < 4

    def test_acknowledge_updates_offset(self):
        mgr = self._mgr()
        cg = ConsumerGroup("grp-1", "events", partition_count=4, active_consumers=1)
        mgr.register_consumer_group(cg)
        msg = mgr.publish("events", "data")
        acked = mgr.acknowledge("grp-1", msg)
        assert acked
        assert cg.committed_offsets.get(msg.partition, 0) == 1

    def test_acknowledge_replenishes_backpressure(self):
        mgr = self._mgr()
        cg = ConsumerGroup("grp-1", "events", partition_count=4)
        mgr.register_consumer_group(cg)
        bp = mgr.backpressure["events"]
        initial_credits = bp._credits
        msg = mgr.publish("events", "data")
        mgr.acknowledge("grp-1", msg)
        assert bp._credits >= initial_credits  # replenished at least partially

    def test_lag_report_empty_when_no_lag(self):
        mgr = self._mgr()
        cg = ConsumerGroup("grp-1", "events", partition_count=4)
        mgr.register_consumer_group(cg)
        report = mgr.lag_report()
        assert report[0]["severity"] == "OK"

    def test_pipeline_health_healthy(self):
        mgr = self._mgr()
        health = mgr.pipeline_health()
        assert health["healthy"]
        assert health["topics"] == 1

    def test_backpressure_blocks_publish(self):
        mgr = StreamingPipelineManager()
        topic = StreamTopic("tight", partition_count=4)
        mgr.create_topic(topic)
        bp = mgr.backpressure["tight"]
        bp._credits = 0   # exhaust credits
        msg = mgr.publish("tight", "data")
        assert msg is None
