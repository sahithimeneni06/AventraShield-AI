'use client'

import { useState, useEffect, useRef } from 'react'
import { useRouter } from 'next/navigation'
import { Download, CheckCircle2, ShieldCheck, FileSpreadsheet, RefreshCw, Zap, AlertTriangle, ArrowRight, Server, Activity } from 'lucide-react'
import { apiClient } from '@/lib/api'

export default function ReleasePage() {
  const router = useRouter()
  const [projectId, setProjectId] = useState<string | null>(null)

  const [metadata, setMetadata] = useState<any>(null)
  const [preview, setPreview] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  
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
      router.push('/upload')
    }
    
    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current)
    }
  }, [router])

  const fetchData = async (id: string) => {
    try {
      const [finalRes, historyRes, previewRes] = await Promise.all([
        apiClient.get(`/projects/${id}/final`),
        apiClient.get(`/projects/${id}/refinement/history`),
        apiClient.get(`/projects/${id}/final/preview`).catch(() => ({ data: { data: null } }))
      ])

      setMetadata(finalRes.data)
      setHistory(historyRes.data.data)
      if (previewRes?.data?.preview) {
        setPreview(previewRes.data)
      }
    } catch (err: any) {
      console.error(err)
      if (err?.code === 'PROJECT_NOT_FOUND') {
        localStorage.removeItem('geneda_project_id')
        router.push('/upload')
      }
    } finally {
      setLoading(false)
    }
  }

  const handleDownload = () => {
    if (!projectId) return
    window.open(`${process.env.NEXT_PUBLIC_API_URL}/projects/${projectId}/download`, '_blank')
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
        router.push('/upload')
      }
    }
  }

  if (!projectId) return null

  const bestVersion = history.length > 0 
    ? [...history].reverse().find(h => h.status === 'accepted' || h.status === 'baseline') || history[0]
    : null

  const isEligible = metadata?.release_eligible && (bestVersion?.quality?.relationship_score || 1.0) >= 0.8 && bestVersion?.quality?.structural_score !== 0.0

  return (
    <div className="max-w-7xl mx-auto space-y-8 animate-in fade-in duration-500 pb-16">
      <div className="text-center pt-12 pb-8">
        <div className={`w-20 h-20 rounded-full flex items-center justify-center mx-auto mb-6 shadow-sm border ${isEligible ? 'bg-emerald-50 border-emerald-100' : 'bg-slate-50 border-slate-200'}`}>
          {isEligible ? (
            <CheckCircle2 className="w-10 h-10 text-emerald-500" />
          ) : (
            <ShieldCheck className="w-10 h-10 text-slate-400" />
          )}
        </div>
        <h2 className="text-4xl font-bold tracking-tight text-slate-900">
          {isEligible ? 'Ready for Release' : 'Validation Complete'}
        </h2>
        <p className="text-slate-500 mt-4 max-w-2xl mx-auto text-lg">
          {isEligible 
            ? 'Your synthetic dataset has been generated, validated, and optimized. It is now ready for secure release.'
            : 'Your synthetic dataset has been generated, but it does not yet meet all release eligibility criteria.'}
        </p>
      </div>

      {!loading && metadata && bestVersion && (
        <div className="grid grid-cols-3 gap-8">
          <div className="col-span-1 space-y-6">
            <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm">
              <h3 className="text-lg font-bold mb-6 flex items-center space-x-3 text-slate-900">
                <ShieldCheck className="w-6 h-6 text-indigo-600" />
                <span>Release Summary</span>
              </h3>

              <div className="space-y-4 text-sm">
                <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                  <span className="text-slate-500 font-medium">Total Rows</span>
                  <span className="text-slate-900 font-bold">{metadata.dataset?.rows || 0}</span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                  <span className="text-slate-500 font-medium">Total Columns</span>
                  <span className="text-slate-900 font-bold">{metadata.dataset?.columns || 0}</span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                  <span className="text-slate-500 font-medium">Structural Validity</span>
                  <span className={bestVersion.quality?.structural_score === 1.0 ? "text-emerald-600 font-bold" : "text-rose-600 font-bold"}>
                    {bestVersion.quality?.structural_score === 1.0 ? '100.0%' : '0.0%'}
                  </span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                  <span className="text-slate-500 font-medium">Marginal Fidelity</span>
                  <span className="text-indigo-600 font-bold">
                    {((bestVersion.quality?.marginal_score || bestVersion.quality?.overall_score || 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                  <span className="text-slate-500 font-medium">Relationship Fidelity</span>
                  <span className={((bestVersion.quality?.relationship_score || 1.0) * 100) >= 80 ? "text-emerald-600 font-bold" : "text-amber-600 font-bold"}>
                    {((bestVersion.quality?.relationship_score || 1.0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                  <span className="text-slate-500 font-medium">Privacy Gate</span>
                  <span className={bestVersion.privacy?.privacy_gate === 'PASS' ? "text-emerald-600 font-bold" : "text-amber-600 font-bold"}>
                    {bestVersion.privacy?.privacy_gate || 'PASS'}
                  </span>
                </div>
                <div className="flex justify-between items-center pt-2">
                  <span className="text-slate-600 font-bold uppercase tracking-wider text-xs">Release Eligibility</span>
                  <span className={`px-4 py-1.5 rounded-full text-xs font-bold ${
                    isEligible
                      ? "bg-emerald-50 text-emerald-600 border border-emerald-200"
                      : "bg-rose-50 text-rose-600 border border-rose-200"
                    }`}>
                    {isEligible ? 'PASS' : 'FAIL'}
                  </span>
                </div>
              </div>
            </div>

            {refining ? (
              <div className="bg-white border border-slate-200 rounded-3xl p-8 flex flex-col shadow-sm">
                <h3 className="text-lg font-bold text-indigo-900 mb-4 flex items-center space-x-2">
                  <RefreshCw className="w-5 h-5 text-indigo-600 animate-spin" />
                  <span>ADAPTIVE REFINEMENT IN PROGRESS</span>
                </h3>
                
                <div className="space-y-4 text-sm bg-slate-50 rounded-xl p-5 border border-slate-100">
                  {refineProgress?.status === 'failed' ? (
                    <div className="text-center p-4">
                      <AlertTriangle className="w-8 h-8 text-rose-500 mx-auto mb-3" />
                      <h4 className="text-rose-700 font-bold mb-1">Refinement failed</h4>
                      <p className="text-rose-600 text-xs font-semibold mb-4">Step: {refineProgress?.current_step || 'unknown'}</p>
                      
                      <div className="bg-rose-50 border border-rose-200 rounded p-3 text-left">
                        <span className="font-bold text-rose-800 block mb-1 text-xs uppercase">Error:</span>
                        <code className="text-rose-700 text-xs font-mono break-all">
                          {refineProgress?.error?.message || refineProgress?.message || JSON.stringify(refineProgress?.error) || 'Unknown error'}
                        </code>
                      </div>
                      
                      <button 
                        onClick={() => setRefining(false)}
                        className="mt-6 px-4 py-2 bg-slate-200 hover:bg-slate-300 text-slate-700 rounded-lg text-sm font-semibold transition-colors"
                      >
                        Go Back
                      </button>
                    </div>
                  ) : (
                    <>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Current Best:</span>
                        <span className="font-bold text-slate-900">V{bestVersion.version}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Iteration:</span>
                        <span className="font-bold text-slate-900">{refineProgress?.iteration || 1} / 10</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Target:</span>
                        <span className="font-mono text-xs font-semibold text-indigo-600 bg-indigo-50 px-2 py-0.5 rounded">{refineProgress?.target_region || 'Relationship Fidelity'}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Strategy:</span>
                        <span className="font-mono text-xs text-slate-700">{refineProgress?.strategy || 'Relationship-Aware Regeneration'}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Current score:</span>
                        <span className="font-bold text-slate-900">{((bestVersion.quality?.relationship_score || 0) * 100).toFixed(1)}%</span>
                      </div>
                      
                      <div className="pt-3 border-t border-slate-200">
                        <div className="flex justify-between mb-2">
                          <span className="text-xs text-slate-500 font-medium uppercase tracking-wider">Progress</span>
                          <span className="text-xs font-bold text-indigo-600">{refineProgress?.progress || 0}%</span>
                        </div>
                        <div className="w-full bg-slate-200 rounded-full h-1.5">
                          <div className={`h-1.5 rounded-full transition-all bg-indigo-600`} style={{ width: `${refineProgress?.progress || 0}%` }}></div>
                        </div>
                        <p className={`text-xs mt-2 italic text-slate-500`}>
                          {refineProgress?.message || 'Diagnosing weak areas...'}
                        </p>
                      </div>
                    </>
                  )}
                </div>
              </div>
            ) : (
              <div className={`${isEligible ? 'bg-emerald-50 border-emerald-200' : 'bg-rose-50 border-rose-200'} rounded-3xl p-8 flex flex-col shadow-sm`}>
                <h3 className={`text-lg font-bold mb-2 flex items-center space-x-2 ${isEligible ? 'text-emerald-900' : 'text-rose-900'}`}>
                  {isEligible ? (
                    <>
                      <CheckCircle2 className="w-5 h-5 text-emerald-600" />
                      <span>RELEASE READY</span>
                    </>
                  ) : (
                    <>
                      <AlertTriangle className="w-5 h-5 text-rose-600" />
                      <span>RELEASE NOT READY</span>
                    </>
                  )}
                </h3>
                
                <p className={`text-sm mb-6 font-medium ${isEligible ? 'text-emerald-800' : 'text-rose-800'}`}>
                  {isEligible 
                    ? "Your synthetic dataset meets all security and fidelity requirements for release."
                    : "Your synthetic dataset does not yet meet Aventra Shield's release requirements."
                  }
                </p>
                
                {!isEligible && (
                  <div className="space-y-4 text-sm bg-white/60 rounded-xl p-5 border border-rose-100 mb-6">
                    <div className="flex justify-between">
                      <span className="text-rose-700 font-semibold">Weakest area:</span>
                      <span className="font-bold text-rose-900">Relationship Fidelity</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-rose-700 font-semibold">Current:</span>
                      <span className="font-bold text-rose-900">{((bestVersion.quality?.relationship_score || 0) * 100).toFixed(1)}%</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-rose-700 font-semibold">Required:</span>
                      <span className="font-bold text-rose-900">85.0%</span>
                    </div>
                    <div className="pt-3 border-t border-rose-200/50">
                      <span className="text-rose-700 font-semibold block mb-1">Reason:</span>
                      <span className="text-rose-800 text-xs leading-relaxed">
                        The generated dataset is not preserving important relationships strongly enough.
                      </span>
                    </div>
                  </div>
                )}
                
                <button 
                  onClick={handleRefine}
                  className={`px-6 py-4 rounded-xl font-medium transition-all w-full flex items-center justify-center space-x-2 shadow-md ${
                    isEligible 
                      ? 'bg-white border border-emerald-200 text-emerald-700 hover:bg-emerald-100 shadow-emerald-900/10'
                      : 'bg-slate-900 hover:bg-slate-800 text-white shadow-slate-900/20'
                  }`}
                >
                  <Zap className={`w-5 h-5 ${isEligible ? 'text-emerald-500' : 'text-amber-400'}`} />
                  <span>{isEligible ? 'REFINE FURTHER' : 'REFINE DATASET'}</span>
                </button>
              </div>
            )}

            <div className="bg-indigo-50/50 border border-indigo-100 rounded-3xl p-6 flex flex-col items-center justify-center text-center shadow-sm">
              <button
                onClick={handleDownload}
                disabled={refining}
                className={`px-6 py-4 rounded-xl font-medium transition-all w-full flex items-center justify-center space-x-2 shadow-md ${
                  refining 
                    ? 'bg-slate-300 text-slate-500 cursor-not-allowed shadow-none'
                    : 'bg-indigo-600 hover:bg-indigo-500 text-white shadow-indigo-600/20'
                }`}
              >
                <Download className="w-5 h-5" />
                <span>Download Synthetic Dataset</span>
              </button>
            </div>
          </div>

          <div className="col-span-2 flex flex-col space-y-8">
            <div className="bg-white border border-slate-200 rounded-3xl overflow-hidden flex flex-col shadow-sm max-h-[400px]">
              <div className="p-6 border-b border-slate-200 bg-slate-50/50">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wider flex items-center space-x-2">
                  <Activity className="w-4 h-4 text-slate-500" />
                  <span>Refinement History</span>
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
                        Relationship: <span className={
                          (h.quality?.relationship_score || 1.0) >= 0.8 ? "text-emerald-600 font-bold" : "text-slate-700 font-bold"
                        }>{((h.quality?.relationship_score || 0) * 100).toFixed(1)}%</span>
                      </p>
                    </div>
                    {h.weak_region && h.weak_region !== 'None' && (
                      <div className="text-right">
                        <span className="block text-[10px] uppercase text-slate-400 font-bold mb-1">Target</span>
                        <span className="font-mono text-xs text-slate-600 bg-white px-2 py-1 rounded shadow-sm">{h.weak_region}</span>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
            
            <div className="bg-white border border-slate-200 rounded-3xl overflow-hidden flex flex-col shadow-sm max-h-[400px]">
              <div className="p-6 border-b border-slate-200 bg-slate-50/50 flex justify-between items-center">
                <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wider flex items-center space-x-2">
                  <Server className="w-4 h-4 text-slate-500" />
                  <span>Data Preview (First 10 Rows)</span>
                </h3>
                {isEligible && (
                  <button 
                    onClick={handleDownload}
                    className="text-xs font-bold text-indigo-600 hover:text-indigo-500 uppercase tracking-wider flex items-center space-x-1"
                  >
                    <span>View Final Dataset</span>
                    <ArrowRight className="w-4 h-4" />
                  </button>
                )}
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
                              {String(row[col])}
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
          </div>
        </div>
      )}
    </div>
  )
}
