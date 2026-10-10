# Aventra Shield — Real-Time Synthetic Stream Engine

## Overview & Purpose

Aventra Shield's **Synthetic Real-Time Stream Engine** transforms validated batch synthetic datasets into continuous, controlled real-time event streams for testing:
- Streaming ML and real-time inference pipelines
- Event-driven microservices and anomaly detection
- IoT monitoring and transaction processing
- Watermark, out-of-order, and late-arrival handling in streaming engines (e.g. Apache Flink, Kafka Streams, Spark Streaming)

> [!IMPORTANT]
> **Simulation Declaration**: Aventra Shield provides controlled real-time event stream simulation and replay from evaluated synthetic datasets. It is **NOT** a source of live real-world data.

---

## Architecture Flow

```
+------------------------------------+
|  Validated Synthetic Tabular Data  | (Exact SHA-256 Hash tracked)
+-----------------+------------------+
                  |
                  v
+-----------------+------------------+
| Stream Scheduler & Eventization    | (Extracts business event IDs & entity keys)
+-----------------+------------------+
                  |
                  v
+-----------------+------------------+
| Timing & Pacing Simulation        | (Event-Time vs. Processing-Time, Jitter)
| Ordering / Delay / Duplicates      | (Out-of-order swaps, Late arrival delay)
+-----------------+------------------+
                  |
                  v
+-----------------+------------------+
| Bounded Replay Engine             | (Configurable Backpressure: block, drop)
+-----------------+------------------+
                  |
         +--------+--------+
         |                 |
         v                 v
+--------+-------+ +-------+--------+
| SSE / HTTP     | | Kafka Adapter  |
+--------+-------+ +-------+--------+
         |                 |
         v                 v
+-----------------+------------------+
| Real-Time AI/ML Stream Consumer    |
+------------------------------------+
```

---

## 1. Event Model: `SyntheticStreamEvent`

Each emitted record is serialized as a self-contained `SyntheticStreamEvent`:

```json
{
  "event_id": "TXN-0001842",
  "sequence_number": 42,
  "event_time": "2026-08-31T14:30:12.250Z",
  "processing_time": "2026-08-31T17:01:04.760Z",
  "event_time_source": "SYNTHETIC_DERIVED",
  "payload": {
    "customer_id": "CUST-000123",
    "account_id": "ACC-9941",
    "transaction_type": "Debit",
    "amount": 182.42,
    "risk_score": 0.12
  },
  "dataset_id": "txtsyn_88e3b2f1",
  "generation_id": "gen_99182a",
  "is_duplicate": false,
  "is_late": false,
  "is_out_of_order": false,
  "delay_ms": 0.0
}
```

### Event-Time vs. Processing-Time
- **`event_time`**: The logical timestamp indicating when the domain event is simulated to have occurred.
- **`processing_time`**: The actual wall-clock emission timestamp when Aventra emits the event.
- **Date-Only Datasets**: When only a calendar date is present in the dataset (e.g. `2026-08-15`), a realistic synthetic time-of-day is generated, preserving the date while marking `event_time_source = SYNTHETIC_DERIVED`.

---

## 2. Replay Modes

1. **`FIXED_RATE`**: Emits events at a constant configurable rate (e.g. 100 events/sec).
2. **`ACCELERATED_REPLAY`**: Replays historical multi-day or multi-week intervals accelerated by a `speed_multiplier` (e.g. 1000x).
3. **`REALTIME_REPLAY`**: Replays inter-arrival intervals matching true historical event deltas.
4. **`BURST_REPLAY`**: Simulates sudden traffic spikes (e.g., base 20 eps bursting to 500 eps for 5s) to test consumer autoscaling and backpressure.
5. **`CUSTOM_RATE`**: Dynamic pacing profiles.

---

## 3. Streaming Resiliency & Testing Features

### Out-of-Order Events
When `allow_out_of_order=True` and `out_of_order_probability > 0`:
- `sequence_number` remains strictly monotonic $(1, 2, 3, \dots)$.
- `event_time` can be older than earlier sequence numbers.
- Enables validation of downstream streaming watermarks and window aggregations.

### Late Events
When `late_event_probability > 0`:
- Processing time is artificially delayed by `late_event_delay_seconds`.

### Duplicate Events
When `duplicate_probability > 0`:
- Identical `event_id` and payload are re-emitted with `is_duplicate=True` for idempotency and deduplication testing.

### Bounded Queue Backpressure
The producer will never cause unbounded memory growth. Supported policies:
- `block`: Producer yields until space is available in `max_queue_size`.
- `drop_oldest`: Drops oldest unconsumed event.
- `drop_newest`: Discards incoming event.
- `fail`: Sets stream status to `FAILED`.

---

## 4. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/streams/start` | Starts a synthetic stream from a validated `dataset_id`. |
| `POST` | `/api/streams/<id>/pause` | Pauses stream emission. |
| `POST` | `/api/streams/<id>/resume` | Resumes paused stream. |
| `POST` | `/api/streams/<id>/stop` | Stops stream and releases resources. |
| `GET` | `/api/streams/<id>/metrics` | Returns live measured metrics (throughput, latency avg/p50/p95/p99, queue depth). |
| `GET` | `/api/streams/<id>/events` | Server-Sent Events (SSE) live event stream transport. |
| `GET` | `/api/streams/<id>/lineage` | Returns exact dataset SHA-256 hash and audit trail (`stream_lineage.json`). |

---

## 5. Measured Performance Benchmarks

Measured on pure CPU (zero LLM / GPU invocation during streaming replay):

| Scenario | Event Count | Target Rate | Measured Rate | Avg Latency | P95 Latency | CPU Eventization | Memory Delta |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Small Batch** | 100 | 10.0 EPS | **9.2 EPS** | 0.00 ms | 0.00 ms | 0.009s | +1.54 MB |
| **Medium Batch** | 1,000 | 100.0 EPS | **64.1 EPS** | 0.01 ms | 0.00 ms | 0.061s | +2.22 MB |
| **Large Batch** | 5,000 | 500.0 EPS | **64.0 EPS** | 0.02 ms | 0.00 ms | 0.272s | +10.27 MB |
| **Stress Test** | 10,000 | 2,000.0 EPS | **499.0 EPS** | 5.02 ms | 0.00 ms | 0.641s | +20.18 MB |
