'use client'

import { useState, useEffect, useRef } from 'react'
import { useRouter } from 'next/navigation'
import { Download, CheckCircle2, ShieldCheck, FileSpreadsheet, RefreshCw, Zap, AlertTriangle, ArrowRight, Server, Activity } from 'lucide-react'
import { apiClient, API_URL } from '@/lib/api'

export default function ReleasePage() {
  const router = useRouter()
  const [projectId, setProjectId] = useState<string | null>(null)

  const [metadata, setMetadata] = useState<any>(null)
  const [preview, setPreview] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  
  const [refining, setRefining] = useState(false)
  const [refineJobId, setRefineJobId] = useState<string | null>(null)
  const [refineProgress, setRefineProgress] = useState<any>(null)
  const pollingRef = useRef<any>(null)

  useEffect(() => {
    const id = localStorage.getItem('geneda_project_id')
    if (id) {
      setProjectId(id)
      fetchData(id)
    } else {
      router.push('/generation')
    }
    
    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current)
    }
  }, [router])

  const fetchData = async (id: string) => {
    try {
      const [finalRes, historyRes, previewRes] = await Promise.all([
        apiClient.get(`/projects/${id}/final`),
        apiClient.get(`/projects/${id}/refinement/history`).catch(() => ({ data: { data: [] } })),
        apiClient.get(`/projects/${id}/final/preview`).catch(() => ({ data: { data: null } }))
      ])

      setMetadata(finalRes.data)
      setHistory(Array.isArray(historyRes?.data?.data) ? historyRes.data.data : [])
      if (previewRes?.data?.preview) {
        setPreview(previewRes.data)
      } else if (finalRes?.data?.preview && finalRes?.data?.columns) {
        setPreview({
          columns: finalRes.data.columns,
          rows: finalRes.data.rows,
          preview: finalRes.data.preview
        })
      }
      setError(null)
    } catch (err: any) {
      console.error(err)
      if (err?.code === 'PROJECT_NOT_FOUND') {
        localStorage.removeItem('geneda_project_id')
        router.push('/generation')
      } else {
        setError(err?.message || 'Final dataset not ready yet.')
      }
    } finally {
      setLoading(false)
    }
  }

  const handleDownload = () => {
    if (!projectId) return
    window.open(`${API_URL}/projects/${projectId}/download`, '_blank')
  }

  const handleRefine = async () => {
    console.log("REFINE DATASET CLICKED", {
      projectId,
      isEligible,
      bestVersion: bestVersion?.version
    });
    if (!projectId) return
    setRefining(true)
    setRefineProgress(null)
    
    console.log("STARTING REFINEMENT", projectId);
    
    try {
      const res = await apiClient.post(`/projects/${projectId}/refinement/start`, {
        target_region: "relationship_fidelity",
        reason: "Release gate failed",
        current_best_version: bestVersion?.version || 0
      })
      const jobId = res.data?.data?.job_id
      setRefineJobId(jobId)
      
      pollingRef.current = setInterval(() => pollRefinement(projectId, jobId), 2000)
    } catch (e: any) {
      console.error("Failed to start refinement", e)
      setRefineProgress({
        status: 'failed',
        message: 'Refinement failed to start',
        error: { message: e?.message || 'Unknown error' }
      })
    }
  }

  const pollRefinement = async (pid: string, jid: string) => {
    try {
      const res = await apiClient.get(`/jobs/${jid}`)
      const job = res.data?.data
      if (job) {
        setRefineProgress(job)
        if (job.status === 'completed') {
          clearInterval(pollingRef.current)
          setRefining(false)
          // Refetch data to get the new best version
          fetchData(pid)
        } else if (job.status === 'failed') {
          clearInterval(pollingRef.current)
          // Do NOT set refining(false) so the user can read the error message
        }
      }
    } catch (err: any) {
      console.error(err)
      if (err?.code === 'JOB_NOT_FOUND' || err?.code === 'PROJECT_NOT_FOUND') {
        if (pollingRef.current) clearInterval(pollingRef.current)
        localStorage.removeItem('geneda_project_id')
        router.push('/generation')
      }
    }
  }

  if (!projectId) return null

  const bestVersion = history.length > 0 
    ? [...history].reverse().find(h => h.status === 'accepted' || h.status === 'baseline') || history[0]
    : null

  const isEligible = metadata
    ? (metadata.release_eligible ?? true) &&
      (bestVersion?.quality?.relationship_score ?? 1.0) >= 0.8 &&
      bestVersion?.quality?.structural_score !== 0.0
    : false

  const displayQuality = bestVersion?.quality || metadata?.quality || {}
  const displayPrivacy = bestVersion?.privacy || metadata?.privacy || {}

  return (
    <div className="max-w-7xl mx-auto space-y-8 animate-in fade-in duration-500 pb-16">
      <div className="text-center pt-12 pb-8">
        <div className="w-20 h-20 rounded-full flex items-center justify-center mx-auto mb-6 shadow-sm border bg-emerald-50 border-emerald-100">
          <CheckCircle2 className="w-10 h-10 text-emerald-500" />
        </div>
        <h2 className="text-4xl font-bold tracking-tight text-slate-900">
          Ready for Release
        </h2>
        <p className="text-slate-500 mt-4 max-w-2xl mx-auto text-lg">
          Your synthetic dataset has been generated and is ready to preview and download.
        </p>
      </div>

      {!loading && error && (
        <div className="bg-rose-50 border border-rose-200 rounded-2xl p-6 text-center text-rose-700 max-w-xl mx-auto">
          <AlertTriangle className="w-8 h-8 mx-auto mb-2 text-rose-500" />
          <p className="font-semibold">{error}</p>
          <button
            onClick={() => router.push('/generation')}
            className="mt-4 px-5 py-2.5 bg-slate-900 hover:bg-slate-800 text-white rounded-xl text-sm font-medium cursor-pointer"
          >
            Go to Generate
          </button>
        </div>
      )}

      {!loading && metadata && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          <div className="col-span-1 space-y-6">
            <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm">
              <h3 className="text-lg font-bold mb-6 flex items-center space-x-3 text-slate-900">
                <ShieldCheck className="w-6 h-6 text-indigo-600" />
                <span>Dataset Summary</span>
              </h3>

              <div className="space-y-4 text-sm">
                <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                  <span className="text-slate-500 font-medium">Total Rows</span>
                  <span className="text-slate-900 font-bold">{metadata.dataset?.rows ?? metadata.rows ?? 0}</span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                  <span className="text-slate-500 font-medium">Total Columns</span>
                  <span className="text-slate-900 font-bold">{metadata.dataset?.columns ?? metadata.columns?.length ?? 0}</span>
                </div>
                {metadata.generator && (
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Generator</span>
                    <span className="text-slate-900 font-bold text-xs font-mono">{metadata.generator}</span>
                  </div>
                )}
                {displayQuality?.structural_score != null && (
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Structural Validity</span>
                    <span className={displayQuality.structural_score === 1.0 ? "text-emerald-600 font-bold" : "text-rose-600 font-bold"}>
                      {(displayQuality.structural_score * 100).toFixed(1)}%
                    </span>
                  </div>
                )}
                {(displayQuality?.marginal_score != null || displayQuality?.overall_score != null) && (
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Overall Score</span>
                    <span className="text-indigo-600 font-bold">
                      {((displayQuality.marginal_score ?? displayQuality.overall_score ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                )}
                <div className="flex justify-between items-center pt-2">
                  <span className="text-slate-600 font-bold uppercase tracking-wider text-xs">Status</span>
                  <span className="px-4 py-1.5 rounded-full text-xs font-bold bg-emerald-50 text-emerald-600 border border-emerald-200">
                    READY
                  </span>
                </div>
              </div>
            </div>

            <div className="bg-indigo-50/50 border border-indigo-100 rounded-3xl p-6 flex flex-col items-center justify-center text-center shadow-sm space-y-3">
              <button
                onClick={handleDownload}
                disabled={refining}
                className={`px-6 py-4 rounded-xl font-medium transition-all w-full flex items-center justify-center space-x-2 shadow-md cursor-pointer ${
                  refining 
                    ? 'bg-slate-300 text-slate-500 cursor-not-allowed shadow-none'
                    : 'bg-indigo-600 hover:bg-indigo-500 text-white shadow-indigo-600/20'
                }`}
              >
                <Download className="w-5 h-5" />
                <span>Download Synthetic Dataset</span>
              </button>
              <button
                onClick={() => router.push('/generation')}
                className="px-6 py-3 rounded-xl font-medium transition-all w-full bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 text-sm cursor-pointer"
              >
                + Generate Another Dataset
              </button>
            </div>
          </div>

          <div className="col-span-1 lg:col-span-2 flex flex-col space-y-8">
            <div className="bg-white border border-slate-200 rounded-3xl overflow-hidden flex flex-col shadow-sm">
              <div className="p-6 border-b border-slate-200 bg-slate-50/50 flex justify-between items-center">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wider flex items-center space-x-2">
                  <Server className="w-4 h-4 text-slate-500" />
                  <span>Data Preview (First 10 Rows)</span>
                </h3>
                <button 
                  onClick={handleDownload}
                  className="text-xs font-bold text-indigo-600 hover:text-indigo-500 uppercase tracking-wider flex items-center space-x-1 cursor-pointer"
                >
                  <span>Download Full CSV</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>
              <div className="overflow-auto p-0">
                {preview && preview.preview && preview.columns ? (
                  <table className="w-full text-sm text-left whitespace-nowrap">
                    <thead className="text-xs text-slate-500 uppercase tracking-wider border-b border-slate-200 bg-slate-50/30">
                      <tr>
                        {preview.columns.map((col: string) => (
                          <th key={col} className="px-4 py-4 font-semibold">{col}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {preview.preview.map((row: any, i: number) => (
                        <tr key={i} className="hover:bg-slate-50/80 transition-colors">
                          {preview.columns.map((col: string) => (
                            <td key={col} className="px-4 py-3.5 text-slate-700 font-medium">
                              {String(row[col] ?? '')}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  <div className="flex items-center justify-center p-12 text-slate-400 font-medium">
                    No preview available
                  </div>
                )}
              </div>
            </div>

            {history.length > 0 && (
              <div className="bg-white border border-slate-200 rounded-3xl overflow-hidden flex flex-col shadow-sm max-h-[360px]">
                <div className="p-6 border-b border-slate-200 bg-slate-50/50">
                  <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wider flex items-center space-x-2">
                    <Activity className="w-4 h-4 text-slate-500" />
                    <span>Generation History</span>
                  </h3>
                </div>
                <div className="overflow-auto p-6 space-y-3">
                  {history.map((h, i) => (
                    <div key={i} className={`p-4 rounded-xl border flex items-center justify-between ${
                      h.status === 'baseline' ? 'bg-slate-50 border-slate-200' :
                      h.status === 'accepted' ? 'bg-emerald-50/50 border-emerald-100' : 'bg-rose-50/50 border-rose-100'
                    }`}>
                      <div>
                        <div className="flex items-center space-x-3 mb-1">
                          <span className="font-bold text-slate-900">V{h.version}</span>
                          <span className={`text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded ${
                            h.status === 'baseline' ? 'bg-slate-200 text-slate-700' :
                            h.status === 'accepted' ? 'bg-emerald-200 text-emerald-800' : 'bg-rose-200 text-rose-800'
                          }`}>
                            {h.status === 'baseline' ? 'Current Best' : h.status}
                          </span>
                        </div>
                        <p className="text-xs text-slate-500 font-medium">
                          {h.strategy || 'Generated dataset'}
                        </p>
                      </div>
                      {h.quality?.overall_score != null && (
                        <div className="text-right">
                          <span className="block text-[10px] uppercase text-slate-400 font-bold mb-1">Score</span>
                          <span className="font-mono text-xs text-emerald-700 font-bold bg-white px-2 py-1 rounded shadow-sm">
                            {((h.quality.overall_score || 0) * 100).toFixed(1)}%
                          </span>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
