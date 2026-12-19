'use client'

import React, { useState, useEffect, useRef } from 'react'
import { 
  Play, Square, Radio, AlertTriangle, Shield, Database, 
  CheckCircle2, AlertOctagon, HelpCircle, Activity 
} from 'lucide-react'

interface DetectionResult {
  classification: 'NORMAL' | 'SUSPICIOUS' | 'ALERT'
  risk_score: number
  reason: string
  flagged_rules: string[]
}

interface StreamEvent {
  event_id: string
  sequence_number: number
  event_time: string
  processing_time: string
  payload: Record<string, any>
  detection?: DetectionResult
}

interface StreamMetrics {
  stream_id: string
  status: string
  events_generated: number
  events_emitted: number
  events_consumed: number
  events_normal: number
  events_suspicious: number
  events_alert: number
  events_per_second: number
  elapsed_seconds: number
}

export default function SyntheticStreamPage() {
  const [datasetId, setDatasetId] = useState<string>('')
  const [streamId, setStreamId] = useState<string | null>(null)
  const [status, setStatus] = useState<string>('idle')
  const [rate, setRate] = useState<number>(10)

  const [metrics, setMetrics] = useState<StreamMetrics | null>(null)
  const [events, setEvents] = useState<StreamEvent[]>([])
  const [error, setError] = useState<string | null>(null)

  // Stream-ready projects for the dropdown
  const [readyProjects, setReadyProjects] = useState<any[]>([])

  const eventSourceRef = useRef<EventSource | null>(null)
  const metricsIntervalRef = useRef<NodeJS.Timeout | null>(null)

  // Load completed projects for the dropdown picker
  useEffect(() => {
    fetch('http://127.0.0.1:5000/api/projects/')
      .then(r => r.json())
      .then(data => {
        if (data.success) {
          const ready = (data.data as any[]).filter(
            p => p.state === 'COMPLETED' && (p.dataset_path || p.dataset_hash)
          )
          setReadyProjects(ready)
        }
      })
      .catch(() => {})
  }, [])

  // Auto-fill active project from localStorage if available
  useEffect(() => {
    const activeProject = localStorage.getItem('geneda_project_id')
    if (activeProject) {
      setDatasetId(activeProject)
    }
  }, [])

  // Poll metrics while stream is active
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
      setError('Please select or specify a banking dataset.')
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
          events_per_second: rate
        })
      })

      const data = await res.json()
      if (!res.ok || !data.success) {
        throw new Error(data.error?.message || 'Failed to start stream')
      }

      setStreamId(data.stream_id)
      setStatus(data.metrics.status)
      setMetrics(data.metrics)

      // Connect SSE Consumer
      if (eventSourceRef.current) {
        eventSourceRef.current.close()
      }

      const sse = new EventSource(`http://127.0.0.1:5000/api/streams/${data.stream_id}/events`)
      eventSourceRef.current = sse

      sse.onmessage = (event) => {
        try {
          const parsed: StreamEvent = JSON.parse(event.data)
          setEvents((prev) => [parsed, ...prev.slice(0, 49)]) // Show most recent 50 transactions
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

  // Format amount helper
  const getAmount = (payload: Record<string, any>) => {
    for (const k of ['amount', 'transaction_amount', 'txn_amount', 'amt']) {
      if (payload[k] !== undefined && payload[k] !== null) {
        const n = Number(payload[k])
        if (!isNaN(n)) return `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
      }
    }
    return '-'
  }

  // Extract account/customer helper
  const getEntity = (payload: Record<string, any>) => {
    for (const k of ['customer_id', 'account_id', 'account_number', 'user_id', 'id']) {
      if (payload[k]) return String(payload[k])
    }
    return '-'
  }

  // Extract transaction type helper
  const getType = (payload: Record<string, any>) => {
    for (const k of ['transaction_type', 'type', 'txn_type', 'payment_method']) {
      if (payload[k]) return String(payload[k])
    }
    return 'Transaction'
  }

  return (
    <div className="max-w-7xl mx-auto space-y-6 animate-in fade-in duration-500 py-8 px-4">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <div className="flex items-center space-x-3 mb-1">
            <span className="p-2 bg-indigo-50 text-indigo-600 rounded-xl">
              <Shield className="w-6 h-6 text-indigo-600" />
            </span>
            <div>
              <h1 className="text-2xl md:text-3xl font-bold text-slate-900">
                Aventra Shield — Real-Time Banking Stream
              </h1>
              <p className="text-slate-500 text-xs md:text-sm">
                Stream synthetic transactions in real time with continuous suspicious activity & fraud detection.
              </p>
            </div>
          </div>
        </div>
        
        {/* Stream Status Badge */}
        <div className="flex items-center space-x-3 self-start md:self-auto">
          <span className="text-xs text-slate-400 font-semibold tracking-wider">STREAM STATUS:</span>
          <span className={`px-3 py-1.5 rounded-full text-xs font-bold uppercase tracking-wider flex items-center space-x-1.5 ${
            status === 'running' ? 'bg-emerald-100 text-emerald-800 ring-2 ring-emerald-500/20' :
            status === 'completed' ? 'bg-blue-100 text-blue-800' :
            status === 'stopped' ? 'bg-slate-200 text-slate-700' : 'bg-slate-100 text-slate-500'
          }`}>
            <span className={`w-2 h-2 rounded-full ${
              status === 'running' ? 'bg-emerald-500 animate-pulse' :
              status === 'completed' ? 'bg-blue-500' :
              status === 'stopped' ? 'bg-slate-400' : 'bg-slate-300'
            }`} />
            <span>{status}</span>
          </span>
        </div>
      </div>

      {error && (
        <div className="p-4 bg-rose-50 border border-rose-200 rounded-xl text-rose-700 text-sm flex items-center space-x-2">
          <AlertTriangle className="w-5 h-5 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Grid: Config & Detection Overview */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Left: Stream Producer Controls */}
        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-5 h-fit">
          <h2 className="text-base font-semibold text-slate-900 flex items-center space-x-2">
            <Database className="w-4 h-4 text-indigo-600" />
            <span>Synthetic Banking Data Source</span>
          </h2>

          <div className="space-y-4 text-sm">
            <div>
              <label className="block font-medium text-slate-700 mb-1">Select Banking Dataset</label>
              {readyProjects.length > 0 && (
                <select
                  value={datasetId}
                  onChange={(e) => setDatasetId(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white text-slate-900 mb-2 focus:ring-2 focus:ring-indigo-500 text-xs"
                >
                  <option value="">— Pick a stream-ready dataset —</option>
                  {readyProjects.map(p => {
                    const label = p.original_prompt
                      ? p.original_prompt.substring(0, 52) + (p.original_prompt.length > 52 ? '…' : '')
                      : (p.dataset_name || p.project_id)
                    return (
                      <option key={p.project_id} value={p.project_id}>
                        {label} ({p.rows ?? p.row_count ?? '?'} rows)
                      </option>
                    )
                  })}
                </select>
              )}
              <input
                type="text"
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                placeholder="Or paste a dataset / project ID manually"
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-slate-900 focus:ring-2 focus:ring-indigo-500 text-xs font-mono"
              />
            </div>

            <div>
              <label className="block font-medium text-slate-700 mb-1">Stream Rate</label>
              <div className="grid grid-cols-3 gap-2">
                {[5, 10, 25].map(r => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setRate(r)}
                    className={`py-1.5 px-3 rounded-lg text-xs font-medium border text-center transition-all ${
                      rate === r 
                        ? 'bg-indigo-50 border-indigo-500 text-indigo-700 font-bold' 
                        : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    {r} tx / sec
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Controls */}
          <div className="pt-3 border-t border-slate-100 flex items-center space-x-2">
            {status !== 'running' ? (
              <button 
                onClick={handleStartStream}
                className="flex-1 py-3 bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl font-medium text-sm transition-all flex items-center justify-center space-x-2 shadow-md shadow-indigo-600/20"
              >
                <Play className="w-4 h-4" />
                <span>Start Stream</span>
              </button>
            ) : (
              <button 
                onClick={handleStopStream}
                className="flex-1 py-3 bg-rose-600 hover:bg-rose-700 text-white rounded-xl font-medium text-sm transition-all flex items-center justify-center space-x-2 shadow-md shadow-rose-600/20"
              >
                <Square className="w-4 h-4" />
                <span>Stop Stream</span>
              </button>
            )}
          </div>
        </div>

        {/* Right: Aventra Shield Detection Summary Cards */}
        <div className="lg:col-span-2 space-y-5">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            
            {/* Total Streamed */}
            <div className="p-4 bg-white border border-slate-200 rounded-xl shadow-sm">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">TOTAL STREAMED</span>
              <p className="text-2xl font-bold mt-1 text-slate-900">
                {metrics?.events_emitted || 0}
              </p>
              <span className="text-xs text-slate-500 mt-0.5 block">
                of {metrics?.events_generated || 0} records
              </span>
            </div>

            {/* Normal Transactions */}
            <div className="p-4 bg-emerald-50/60 border border-emerald-200 rounded-xl shadow-sm">
              <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-700 flex items-center space-x-1">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                <span>NORMAL</span>
              </span>
              <p className="text-2xl font-bold mt-1 text-emerald-700">
                {metrics?.events_normal || 0}
              </p>
              <span className="text-xs text-emerald-600 mt-0.5 block">Baseline verified</span>
            </div>

            {/* Suspicious Transactions */}
            <div className="p-4 bg-amber-50/60 border border-amber-200 rounded-xl shadow-sm">
              <span className="text-[10px] font-bold uppercase tracking-wider text-amber-700 flex items-center space-x-1">
                <HelpCircle className="w-3.5 h-3.5 text-amber-600" />
                <span>SUSPICIOUS</span>
              </span>
              <p className="text-2xl font-bold mt-1 text-amber-700">
                {metrics?.events_suspicious || 0}
              </p>
              <span className="text-xs text-amber-600 mt-0.5 block">Elevated risk pattern</span>
            </div>

            {/* Critical Alerts */}
            <div className="p-4 bg-rose-50/60 border border-rose-200 rounded-xl shadow-sm">
              <span className="text-[10px] font-bold uppercase tracking-wider text-rose-700 flex items-center space-x-1">
                <AlertOctagon className="w-3.5 h-3.5 text-rose-600" />
                <span>ALERTS</span>
              </span>
              <p className="text-2xl font-bold mt-1 text-rose-700">
                {metrics?.events_alert || 0}
              </p>
              <span className="text-xs text-rose-600 mt-0.5 block">High risk / fraud flag</span>
            </div>

          </div>

          {/* Live Aventra Shield Banking Transaction Feed */}
          <div className="bg-slate-900 rounded-2xl p-5 border border-slate-800 shadow-xl space-y-3">
            <div className="flex justify-between items-center text-slate-300 text-xs border-b border-slate-800 pb-2">
              <div className="flex items-center space-x-2 font-mono">
                <span className={`w-2 h-2 rounded-full ${status === 'running' ? 'bg-emerald-400 animate-ping' : 'bg-slate-500'}`} />
                <span className="font-semibold text-slate-200">REAL-TIME AVENTRA SHIELD DETECTION FEED</span>
              </div>
              <span className="text-slate-400 font-mono text-[11px]">
                {events.length} transactions in view
              </span>
            </div>

            <div className="h-96 overflow-y-auto space-y-2.5 font-mono text-xs pr-1">
              {events.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-slate-500 space-y-2">
                  <Activity className="w-8 h-8 opacity-40" />
                  <span>Stream idle. Pick a dataset and click &quot;Start Stream&quot; to begin real-time detection.</span>
                </div>
              ) : (
                events.map((ev) => {
                  const classification = ev.detection?.classification || 'NORMAL'
                  const isAlert = classification === 'ALERT'
                  const isSuspicious = classification === 'SUSPICIOUS'

                  return (
                    <div 
                      key={`${ev.event_id}-${ev.sequence_number}`} 
                      className={`p-3 rounded-xl border transition-all ${
                        isAlert 
                          ? 'bg-rose-950/40 border-rose-700/60 text-rose-100 ring-1 ring-rose-500/30' 
                          : isSuspicious 
                          ? 'bg-amber-950/30 border-amber-700/50 text-amber-100' 
                          : 'bg-slate-800/80 border-slate-700/60 text-slate-200'
                      }`}
                    >
                      {/* Top Row: IDs & Classification Badge */}
                      <div className="flex justify-between items-center text-[11px] mb-1.5">
                        <span className="text-indigo-400 font-semibold">
                          #{ev.sequence_number} • {ev.event_id}
                        </span>

                        <div className="flex items-center space-x-2">
                          <span className="text-slate-400 text-[10px] hidden sm:inline">
                            {ev.event_time.split(' ')[1] || ev.event_time}
                          </span>

                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider flex items-center space-x-1 ${
                            isAlert ? 'bg-rose-600 text-white animate-pulse' :
                            isSuspicious ? 'bg-amber-500 text-slate-900 font-bold' :
                            'bg-emerald-600/90 text-white'
                          }`}>
                            {isAlert ? '🚨 ALERT' : isSuspicious ? '⚠ SUSPICIOUS' : '✓ NORMAL'}
                          </span>
                        </div>
                      </div>

                      {/* Middle Row: Banking Transaction Details */}
                      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-300">
                        <span>
                          <strong className="text-slate-400 font-normal">Entity: </strong>
                          <span className="text-slate-200">{getEntity(ev.payload)}</span>
                        </span>
                        <span>
                          <strong className="text-slate-400 font-normal">Type: </strong>
                          <span className="text-slate-200">{getType(ev.payload)}</span>
                        </span>
                        <span>
                          <strong className="text-slate-400 font-normal">Amount: </strong>
                          <span className="font-bold text-white">{getAmount(ev.payload)}</span>
                        </span>
                        {ev.detection?.risk_score !== undefined && (
                          <span className="text-[11px]">
                            <strong className="text-slate-400 font-normal">Risk: </strong>
                            <span className={isAlert ? 'text-rose-400 font-bold' : isSuspicious ? 'text-amber-400 font-bold' : 'text-emerald-400'}>
                              {Math.round(ev.detection.risk_score * 100)}%
                            </span>
                          </span>
                        )}
                      </div>

                      {/* Bottom Row: Aventra Shield Detection Verdict */}
                      {ev.detection && (
                        <div className="mt-1 pt-1 border-t border-slate-700/40 text-[11px] text-slate-300 flex items-center justify-between">
                          <span className="truncate">
                            <span className="text-slate-400">Decision: </span>
                            {ev.detection.reason}
                          </span>
                        </div>
                      )}
                    </div>
                  )
                })
              )}
            </div>
          </div>

        </div>
      </div>
    </div>
  )
}
