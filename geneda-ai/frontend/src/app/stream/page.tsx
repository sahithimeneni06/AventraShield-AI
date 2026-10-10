'use client'

import React, { useState, useEffect, useRef } from 'react'
import { 
  Play, Pause, Square, Activity, Radio, RefreshCw, 
  Clock, AlertTriangle, Copy, Shield, Database, ArrowRight, CheckCircle2 
} from 'lucide-react'

interface StreamEvent {
  event_id: string
  event_time: string
  processing_time: string
  sequence_number: number
  payload: Record<string, any>
  source_dataset_id: string
  is_duplicate?: boolean
  is_late?: boolean
  is_out_of_order?: boolean
  delay_ms?: number
}

interface StreamMetrics {
  stream_id: string
  status: string
  events_generated: number
  events_emitted: number
  events_consumed: number
  events_per_second: number
  average_latency_ms: number
  p95_latency_ms: number
  p99_latency_ms: number
  late_events: number
  out_of_order_events: number
  duplicate_events: number
  dropped_events: number
  queue_depth: number
  elapsed_seconds: number
}

export default function SyntheticStreamPage() {
  const [datasetId, setDatasetId] = useState<string>('')
  const [streamId, setStreamId] = useState<string | null>(null)
  const [status, setStatus] = useState<string>('idle')
  const [rate, setRate] = useState<number>(20)
  const [mode, setMode] = useState<string>('fixed_rate')
  const [allowOutOfOrder, setAllowOutOfOrder] = useState<boolean>(false)
  const [outOfOrderProb, setOutOfOrderProb] = useState<number>(0.1)
  const [lateProb, setLateProb] = useState<number>(0.05)
  const [dupProb, setDupProb] = useState<number>(0.0)
  const [jitterMs, setJitterMs] = useState<number>(5)
  const [modelEndpoint, setModelEndpoint] = useState<string>('')

  const [metrics, setMetrics] = useState<StreamMetrics | null>(null)
  const [events, setEvents] = useState<StreamEvent[]>([])
  const [error, setError] = useState<string | null>(null)

  const eventSourceRef = useRef<EventSource | null>(null)
  const metricsIntervalRef = useRef<NodeJS.Timeout | null>(null)

  // Try loading active project_id from localStorage
  useEffect(() => {
    const activeProject = localStorage.getItem('geneda_project_id')
    if (activeProject) {
      setDatasetId(activeProject)
    }
  }, [])

  // Poll metrics when stream is active
  useEffect(() => {
    if (streamId && (status === 'running' || status === 'paused')) {
      metricsIntervalRef.current = setInterval(async () => {
        try {
          const res = await fetch(`http://127.0.0.1:5000/api/streams/${streamId}/metrics`)
          if (res.ok) {
            const data = await res.json()
            if (data.success) {
              setMetrics(data.metrics)
              setStatus(data.metrics.status)
            }
          }
        } catch (err) {
          console.error("Failed to fetch stream metrics", err)
        }
      }, 500)
    } else {
      if (metricsIntervalRef.current) {
        clearInterval(metricsIntervalRef.current)
      }
    }
    return () => {
      if (metricsIntervalRef.current) clearInterval(metricsIntervalRef.current)
    }
  }, [streamId, status])

  const handleStartStream = async () => {
    if (!datasetId) {
      setError('Please provide a valid dataset ID.')
      return
    }
    setError(null)
    setEvents([])

    try {
      const res = await fetch('http://127.0.0.1:5000/api/streams/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: datasetId,
          events_per_second: rate,
          mode,
          jitter_ms: jitterMs,
          allow_out_of_order: allowOutOfOrder,
          out_of_order_probability: allowOutOfOrder ? outOfOrderProb : 0.0,
          late_event_probability: lateProb,
          duplicate_probability: dupProb,
          model_endpoint: modelEndpoint || undefined
        })
      })

      const data = await res.json()
      if (!res.ok || !data.success) {
        throw new Error(data.error?.message || 'Failed to start stream')
      }

      setStreamId(data.stream_id)
      setStatus(data.metrics.status)
      setMetrics(data.metrics)

      // Connect SSE subscriber
      if (eventSourceRef.current) {
        eventSourceRef.current.close()
      }

      const sse = new EventSource(`http://127.0.0.1:5000/api/streams/${data.stream_id}/events`)
      eventSourceRef.current = sse

      sse.onmessage = (event) => {
        try {
          const parsed: StreamEvent = JSON.parse(event.data)
          setEvents((prev) => [parsed, ...prev.slice(0, 49)]) // Keep last 50 events in view
        } catch (e) {
          console.error("SSE parse error", e)
        }
      }

      sse.addEventListener('complete', () => {
        setStatus('completed')
        sse.close()
      })

      sse.onerror = () => {
        sse.close()
      }
    } catch (err: any) {
      setError(err.message || 'Stream connection error')
    }
  }

  const handlePauseStream = async () => {
    if (!streamId) return
    try {
      const res = await fetch(`http://127.0.0.1:5000/api/streams/${streamId}/pause`, { method: 'POST' })
      const data = await res.json()
      if (data.success) {
        setStatus('paused')
        setMetrics(data.metrics)
      }
    } catch (err: any) {
      setError(err.message)
    }
  }

  const handleResumeStream = async () => {
    if (!streamId) return
    try {
      const res = await fetch(`http://127.0.0.1:5000/api/streams/${streamId}/resume`, { method: 'POST' })
      const data = await res.json()
      if (data.success) {
        setStatus('running')
        setMetrics(data.metrics)
      }
    } catch (err: any) {
      setError(err.message)
    }
  }

  const handleStopStream = async () => {
    if (!streamId) return
    try {
      const res = await fetch(`http://127.0.0.1:5000/api/streams/${streamId}/stop`, { method: 'POST' })
      const data = await res.json()
      if (data.success) {
        setStatus('stopped')
        setMetrics(data.metrics)
      }
      if (eventSourceRef.current) {
        eventSourceRef.current.close()
      }
    } catch (err: any) {
      setError(err.message)
    }
  }

  return (
    <div className="max-w-7xl mx-auto space-y-8 animate-in fade-in duration-500 py-8 px-4">
      {/* Header */}
      <div className="flex justify-between items-center border-b border-slate-200 pb-5">
        <div>
          <div className="flex items-center space-x-3 mb-1">
            <span className="p-2 bg-indigo-50 text-indigo-600 rounded-xl">
              <Radio className="w-6 h-6 animate-pulse" />
            </span>
            <h1 className="text-3xl font-bold text-slate-900">Synthetic Real-Time Stream Engine</h1>
          </div>
          <p className="text-slate-500 text-sm">
            Continuous event playback with event-time vs processing-time simulation, jitter, out-of-order arrivals, and backpressure.
          </p>
        </div>
        
        {/* Status Badge */}
        <div className="flex items-center space-x-3">
          <span className="text-xs text-slate-400 font-medium">STREAM STATUS:</span>
          <span className={`px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wider ${
            status === 'running' ? 'bg-emerald-100 text-emerald-700 ring-2 ring-emerald-400/30' :
            status === 'paused' ? 'bg-amber-100 text-amber-700' :
            status === 'completed' ? 'bg-blue-100 text-blue-700' :
            status === 'stopped' ? 'bg-slate-200 text-slate-700' : 'bg-slate-100 text-slate-500'
          }`}>
            {status}
          </span>
        </div>
      </div>

      {error && (
        <div className="p-4 bg-rose-50 border border-rose-200 rounded-xl text-rose-700 text-sm flex items-center space-x-2">
          <AlertTriangle className="w-5 h-5 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Grid: Config & Live Metrics */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left: Configuration Panel */}
        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-5">
          <h2 className="text-base font-semibold text-slate-900 flex items-center space-x-2">
            <Database className="w-4 h-4 text-indigo-600" />
            <span>Stream Source & Configuration</span>
          </h2>

          <div className="space-y-4 text-sm">
            <div>
              <label className="block font-medium text-slate-700 mb-1">Dataset / Project ID</label>
              <input 
                type="text"
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                placeholder="e.g. project_123 or dataset hash"
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-slate-900 focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Replay Mode</label>
                <select 
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-slate-900"
                >
                  <option value="fixed_rate">Fixed Rate</option>
                  <option value="inter_arrival">Inter-Arrival</option>
                  <option value="burst">Burst Traffic</option>
                  <option value="historical_replay">Historical Time</option>
                </select>
              </div>

              <div>
                <label className="block font-medium text-slate-700 mb-1">Rate (Events/sec)</label>
                <input 
                  type="number"
                  value={rate}
                  min={1}
                  max={1000}
                  onChange={(e) => setRate(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg text-slate-900"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Jitter (ms)</label>
                <input 
                  type="number"
                  value={jitterMs}
                  min={0}
                  max={100}
                  onChange={(e) => setJitterMs(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg text-slate-900"
                />
              </div>

              <div>
                <label className="block font-medium text-slate-700 mb-1">Late Prob (0-1)</label>
                <input 
                  type="number"
                  step="0.01"
                  min={0}
                  max={1}
                  value={lateProb}
                  onChange={(e) => setLateProb(Number(e.target.value))}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg text-slate-900"
                />
              </div>
            </div>

            <div className="flex items-center justify-between p-3 bg-slate-50 rounded-xl border border-slate-100">
              <div>
                <span className="font-medium text-slate-900 block">Out-of-Order Simulation</span>
                <span className="text-xs text-slate-500">Emit events with older event times</span>
              </div>
              <input 
                type="checkbox"
                checked={allowOutOfOrder}
                onChange={(e) => setAllowOutOfOrder(e.target.checked)}
                className="w-4 h-4 text-indigo-600 rounded"
              />
            </div>

            <div>
              <label className="block font-medium text-slate-700 mb-1">Optional Model Inference Endpoint</label>
              <input 
                type="text"
                value={modelEndpoint}
                onChange={(e) => setModelEndpoint(e.target.value)}
                placeholder="https://api.model.internal/predict"
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-slate-900 text-xs"
              />
            </div>
          </div>

          {/* Controls */}
          <div className="pt-2 border-t border-slate-100 flex items-center space-x-2">
            {status !== 'running' && status !== 'paused' ? (
              <button 
                onClick={handleStartStream}
                className="flex-1 py-2.5 bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl font-medium text-sm transition-all flex items-center justify-center space-x-2 shadow-md shadow-indigo-600/20"
              >
                <Play className="w-4 h-4" />
                <span>Start Stream</span>
              </button>
            ) : status === 'running' ? (
              <button 
                onClick={handlePauseStream}
                className="flex-1 py-2.5 bg-amber-600 hover:bg-amber-700 text-white rounded-xl font-medium text-sm transition-all flex items-center justify-center space-x-2"
              >
                <Pause className="w-4 h-4" />
                <span>Pause</span>
              </button>
            ) : (
              <button 
                onClick={handleResumeStream}
                className="flex-1 py-2.5 bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl font-medium text-sm transition-all flex items-center justify-center space-x-2"
              >
                <Play className="w-4 h-4" />
                <span>Resume</span>
              </button>
            )}

            {(status === 'running' || status === 'paused') && (
              <button 
                onClick={handleStopStream}
                className="px-4 py-2.5 bg-slate-200 hover:bg-slate-300 text-slate-700 rounded-xl font-medium text-sm transition-all flex items-center justify-center"
              >
                <Square className="w-4 h-4" />
              </button>
            )}
          </div>
        </div>

        {/* Right: Metrics Dashboard */}
        <div className="lg:col-span-2 space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <MetricCard 
              label="EMITTED / TOTAL"
              value={`${metrics?.events_emitted || 0} / ${metrics?.events_generated || 0}`}
              sub={`${metrics?.events_consumed || 0} consumed`}
            />
            <MetricCard 
              label="MEASURED RATE"
              value={`${metrics?.events_per_second || 0} eps`}
              sub={`Target: ${rate} eps`}
              highlight
            />
            <MetricCard 
              label="AVG LATENCY"
              value={`${metrics?.average_latency_ms || 0} ms`}
              sub={`p95: ${metrics?.p95_latency_ms || 0} ms`}
            />
            <MetricCard 
              label="QUEUE DEPTH"
              value={`${metrics?.queue_depth || 0}`}
              sub={`${metrics?.dropped_events || 0} dropped`}
            />
          </div>

          <div className="grid grid-cols-3 gap-4">
            <div className="p-4 bg-white border border-slate-200 rounded-xl text-center">
              <span className="text-xs text-slate-400 font-medium">LATE ARRIVALS</span>
              <p className="text-2xl font-bold text-amber-600 mt-1">{metrics?.late_events || 0}</p>
            </div>
            <div className="p-4 bg-white border border-slate-200 rounded-xl text-center">
              <span className="text-xs text-slate-400 font-medium">OUT-OF-ORDER</span>
              <p className="text-2xl font-bold text-purple-600 mt-1">{metrics?.out_of_order_events || 0}</p>
            </div>
            <div className="p-4 bg-white border border-slate-200 rounded-xl text-center">
              <span className="text-xs text-slate-400 font-medium">DUPLICATES</span>
              <p className="text-2xl font-bold text-blue-600 mt-1">{metrics?.duplicate_events || 0}</p>
            </div>
          </div>

          {/* Live Event Stream Viewer */}
          <div className="bg-slate-900 rounded-2xl p-5 border border-slate-800 shadow-xl space-y-3">
            <div className="flex justify-between items-center text-slate-300 text-xs border-b border-slate-800 pb-2">
              <div className="flex items-center space-x-2 font-mono">
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping"></span>
                <span>LIVE SYNTHETIC EVENT STREAM (SSE)</span>
              </div>
              <span>Showing last 50 events</span>
            </div>

            <div className="h-80 overflow-y-auto space-y-2 font-mono text-xs pr-1">
              {events.length === 0 ? (
                <div className="h-full flex items-center justify-center text-slate-600">
                  <span>Stream idle. Click &quot;Start Stream&quot; to emit live synthetic events.</span>
                </div>
              ) : (
                events.map((ev) => (
                  <div key={`${ev.event_id}-${ev.sequence_number}`} className="p-3 bg-slate-800/80 rounded-lg border border-slate-700/60 text-slate-200 space-y-1 hover:border-slate-600 transition-colors">
                    <div className="flex justify-between items-center text-[11px]">
                      <span className="text-indigo-400 font-semibold">#{ev.sequence_number} — {ev.event_id}</span>
                      <div className="flex items-center space-x-2">
                        {ev.is_late && <span className="px-1.5 py-0.5 bg-amber-500/20 text-amber-400 rounded text-[10px]">LATE</span>}
                        {ev.is_out_of_order && <span className="px-1.5 py-0.5 bg-purple-500/20 text-purple-400 rounded text-[10px]">OUT-OF-ORDER</span>}
                        {ev.is_duplicate && <span className="px-1.5 py-0.5 bg-blue-500/20 text-blue-400 rounded text-[10px]">DUP</span>}
                        <span className="text-slate-400">evt: {ev.event_time.split(' ')[1]} | proc: {ev.processing_time.split(' ')[1]}</span>
                      </div>
                    </div>
                    <div className="text-slate-300 text-[11px] truncate">
                      {JSON.stringify(ev.payload)}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function MetricCard({ label, value, sub, highlight }: { label: string; value: string; sub: string; highlight?: boolean }) {
  return (
    <div className={`p-4 rounded-xl border ${highlight ? 'bg-indigo-50/50 border-indigo-200' : 'bg-white border-slate-200'} shadow-sm`}>
      <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">{label}</span>
      <p className={`text-xl font-bold mt-1 ${highlight ? 'text-indigo-600' : 'text-slate-900'}`}>{value}</p>
      <span className="text-xs text-slate-500 mt-0.5 block">{sub}</span>
    </div>
  )
}
