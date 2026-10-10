# Aventra Shield — Stream Semantics Reference

> **Simulation Declaration**: Aventra Shield's Synthetic Real-Time Stream provides
> controlled real-time-like event simulation/replay from validated synthetic datasets.
> It is NOT a source of live real-world data.

---

## 1. Event Model: `SyntheticStreamEvent`

Every emitted event is a self-contained, immutable record:

| Field | Type | Description |
|:------|:-----|:------------|
| `event_id` | string | Business-level identifier (e.g. `TXN-00042`). Extracted from source dataset when available. |
| `sequence_number` | int | Strictly monotonic counter (1, 2, 3, ...). Never resets within a stream. |
| `event_time` | ISO string | Simulated domain timestamp of when the event logically occurred. |
| `processing_time` | ISO string | Wall-clock UTC timestamp of when Aventra Shield emitted the event. |
| `event_time_source` | enum | `ORIGINAL_TIMESTAMP` or `SYNTHETIC_DERIVED` (when only a date was present). |
| `payload` | dict | Original dataset row values. Never modified during streaming. |
| `dataset_id` | string | Source dataset identifier. |
| `generation_id` | string | Generation job identifier (optional). |
| `is_duplicate` | bool | True if this event is a deliberate duplicate for deduplication testing. |
| `is_late` | bool | True if this event has artificial processing delay. |
| `is_out_of_order` | bool | True if this event's `event_time` is earlier than its predecessor's. |
| `delay_ms` | float | Artificial delay applied to this event (0.0 if not late). |

---

## 2. Event-Time vs. Processing-Time

These are always separate timestamps with different semantics:

### `event_time`
- Represents when the business event is simulated to have occurred in the domain.
- Derived from the source dataset's timestamp column, or synthetically generated.
- May be non-monotonic when `allow_out_of_order=True`.

### `processing_time`
- Represents the actual wall-clock UTC moment when Aventra emitted the event.
- Always reflects real emission time.
- Always monotonically increasing (within a single stream).

### Date-Only Datasets
When the source dataset contains only a date (e.g. `2026-08-15`):
- A realistic synthetic time-of-day is generated using weighted hour distributions.
- The original calendar date is preserved.
- `event_time_source` is set to `SYNTHETIC_DERIVED`.
- The source dataset is NEVER modified.

---

## 3. Sequence Numbers

`sequence_number` is a strictly monotonic counter starting at 1.

**Invariant**: For any events `a` and `b` where `a.sequence_number < b.sequence_number`:
- `a` was emitted before `b`
- `a.processing_time <= b.processing_time`
- `a.event_time` may or may not be earlier than `b.event_time` (see Out-of-Order)

This allows downstream consumers to:
- Detect gaps (missing events)
- Detect duplicates (same `event_id`, different `sequence_number`)
- Determine emission order unambiguously

---

## 4. Out-of-Order Events

When `allow_out_of_order=True` and `out_of_order_probability > 0`:

- Adjacent events have their `event_time` values swapped.
- `sequence_number` remains strictly monotonic.
- `is_out_of_order=True` is set on affected events.

**Example**:
```
sequence=10  event_time=14:10:10   is_out_of_order=True
sequence=11  event_time=14:10:06   is_out_of_order=True   ← earlier event_time
sequence=12  event_time=14:10:15   is_out_of_order=False
```

**Use case**: Testing stream processor watermarks, windowed aggregations, and late-arrival handling.

---

## 5. Late Events

When `late_event_probability > 0`:

- Selected events receive `is_late=True` and `delay_ms = late_event_delay_seconds * 1000`.
- The replay engine adds the delay to the pacing interval for that event.
- This simulates events that arrive significantly after their `event_time`.

**Semantics**: A late event has `event_time` that is significantly earlier than `processing_time`, mimicking network delays or slow upstream producers.

---

## 6. Duplicate Events

When `duplicate_probability > 0`:

- After emitting an event, a deep copy is created with:
  - `is_duplicate=True`
  - Same `event_id` as the original
  - Next `sequence_number` (unique)
  - Identical `payload` (never modified)

**Use case**: Testing consumer deduplication and idempotency logic.

**Note**: Duplicate events have different `sequence_number`s but identical `event_id`s.

---

## 7. Replay Modes

| Mode | Pacing Strategy |
|:-----|:----------------|
| `FIXED_RATE` | Constant `events_per_second` rate. |
| `REALTIME_REPLAY` | Preserves original inter-arrival intervals from `event_time` deltas. |
| `ACCELERATED_REPLAY` | Replays historical intervals compressed by `speed_multiplier`. |
| `BURST_REPLAY` | Alternates between `base_rate` and `burst_rate` based on `burst_probability`. |
| `CUSTOM_RATE` | Same as `FIXED_RATE` (reserved for future dynamic profiles). |

---

## 8. Backpressure

The replay engine uses a bounded queue (`max_queue_size`) between the producer thread and consumers.

| Policy | Behavior |
|:-------|:---------|
| `block` | Producer blocks until queue has space (up to 5s timeout). |
| `drop_oldest` | Discards the oldest unconsumed event to make room. |
| `drop_newest` | Discards the incoming event if queue is full. |
| `fail` | Sets stream status to `FAILED` immediately. |

**Invariant**: The queue never exceeds `max_queue_size`. No unbounded memory growth.

---

## 9. Delivery Semantics

### Current Transport: Server-Sent Events (SSE)
- **Delivery guarantee**: At-most-once over HTTP/SSE.
- SSE is a unidirectional server-push protocol over HTTP.
- If the client disconnects, events emitted during disconnection are lost.
- No acknowledgment mechanism.

### With Duplicate Simulation
- When `duplicate_probability > 0`, the stream provides at-least-once semantics from the producer's perspective.
- Consumers must implement their own deduplication using `event_id`.

### Important Disclaimers
- Aventra Shield does **NOT** provide exactly-once delivery guarantees.
- Exactly-once semantics require distributed transaction coordination that is outside the scope of this replay engine.
- The Kafka adapter delegates delivery guarantees to the Kafka broker configuration.

---

## 10. Stream Lineage

Every stream creates a `stream_lineage.json` record:

```json
{
  "stream_id": "stream_a1b2c3d4e5f6",
  "dataset_id": "txtsyn_88e3b2f1",
  "generation_id": "gen_99182a",
  "dataset_hash": "d56a0d900df732b...",
  "stream_config": { "mode": "FIXED_RATE", ... },
  "seed": 1847293651,
  "start_time": "2026-08-31 17:01:06",
  "stop_time": "2026-08-31 17:01:12",
  "events_emitted": 1000,
  "status": "completed"
}
```

### Dataset Hash Verification
- Before streaming, the source dataset's SHA-256 hash is computed.
- This hash is stored in lineage.
- This ensures full traceability: synthetic dataset → stream → consumer.

### Seed Policy
- **Default**: Cryptographically random seed (via `secrets.randbelow(2^31)`) per stream.
- **Reproducible mode**: Supply an explicit `seed` in `StreamConfig`.
- The seed is always persisted in lineage.

---

## 11. Source Data Immutability

**Invariant**: The streaming layer NEVER modifies the source synthetic dataset.

- Payload fields (`amount`, `risk_score`, `transaction_type`, etc.) are emitted exactly as generated.
- No values are regenerated, recalculated, or perturbed during streaming.
- The source DataFrame's SHA-256 hash before and after replay must be identical.

This ensures that quality evaluations (fidelity, privacy, ML utility) performed on the batch dataset remain valid for the streamed events.

---

## 12. Stream Lifecycle States

```
created → starting → running → completed
                        ↓           
                      paused → running (resumed)
                        ↓
                      stopped
                        
              (any) → failed
```

| State | Description |
|:------|:------------|
| `created` | Stream initialized, events scheduled, not yet emitting. |
| `starting` | Producer thread spawning. |
| `running` | Actively emitting events. |
| `paused` | Emission suspended; sequence numbers preserved. |
| `completed` | All events emitted successfully. |
| `stopped` | Manually terminated; resources released. |
| `failed` | Error condition (queue overflow with FAIL policy, etc.). |

**Invariant**: A stream is never simultaneously `running` and `completed`.
