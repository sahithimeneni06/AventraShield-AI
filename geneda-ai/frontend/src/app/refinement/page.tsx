'use client'

import { useState, useEffect, useRef } from 'react'
import { useRouter } from 'next/navigation'
import { RefreshCw, Play, Loader2, CheckCircle2, AlertCircle, ArrowRight } from 'lucide-react'
import { apiClient } from '@/lib/api'

export default function RefinementPage() {
  const router = useRouter()
  const [projectId, setProjectId] = useState<string | null>(null)
  
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  
  const [jobId, setJobId] = useState<string | null>(null)
  const [jobStatus, setJobStatus] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  
  const pollingRef = useRef<NodeJS.Timeout | null>(null)

  useEffect(() => {
    const id = localStorage.getItem('geneda_project_id')
    if (id) {
      setProjectId(id)
      checkProjectState(id)
    } else {
      router.push('/generation')
    }
    
    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current)
    }
  }, [router])

  const checkProjectState = async (id: string) => {
    try {
      const res = await apiClient.get(`/projects/${id}`)
      const state = res.data.data.state
      if (state === 'COMPLETED') {
        fetchHistory(id)
      }
    } catch (e) {
      // Ignore
    }
  }

  const fetchHistory = async (id: string) => {
    try {
      const res = await apiClient.get(`/projects/${id}/refinement/history`)
      setHistory(res.data.data)
    } catch (err) {}
  }

  const handleStartRefinement = async () => {
    if (!projectId) return
    setLoading(true)
    setError(null)

    try {
      const response = await apiClient.post(`/projects/${projectId}/refinement/start`)
      const newJobId = response.data.data.job_id
      setJobId(newJobId)
      
      pollingRef.current = setInterval(() => pollJob(projectId, newJobId), 2000)
    } catch (err: any) {
      setError(err.message || 'Failed to start refinement')
      setLoading(false)
    }
  }

  const pollJob = async (pId: string, jId: string) => {
    try {
      const res = await apiClient.get(`/jobs/${jId}`)
      const job = res.data.data
      setJobStatus(job)
      
      if (job.status === 'completed' || job.status === 'failed') {
        if (pollingRef.current) clearInterval(pollingRef.current)
        setLoading(false)
        if (job.status === 'completed') {
          fetchHistory(pId)
        }
      }
    } catch (err) {}
  }

  if (!projectId) return null

  const isCompleted = jobStatus?.status === 'completed' || history.length > 0

  return (
    <div className="max-w-5xl mx-auto space-y-8 animate-in fade-in duration-500">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-3xl font-bold tracking-tight text-slate-900">Self-Refinement</h2>
          <p className="text-slate-500 mt-2">Iteratively optimize the dataset to balance privacy and quality.</p>
        </div>
        {!isCompleted && !loading && !jobStatus && (
          <button 
            onClick={handleStartRefinement}
            className="px-6 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl font-medium transition-all flex items-center space-x-2 shadow-md shadow-indigo-600/20"
          >
            <Play className="w-4 h-4 fill-current" />
            <span>Start Refinement</span>
          </button>
        )}
      </div>

      {error && (
        <div className="p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-center space-x-3 text-rose-700 shadow-sm">
          <AlertCircle className="w-5 h-5 flex-shrink-0" />
          <p className="font-medium">{error}</p>
        </div>
      )}

      {jobStatus && !isCompleted && (
        <div className="bg-white border border-slate-200 rounded-3xl p-10 text-center max-w-xl mx-auto shadow-sm">
          <div className="w-20 h-20 bg-indigo-50 rounded-full flex items-center justify-center mx-auto mb-6">
            <RefreshCw className="w-10 h-10 text-indigo-600 animate-spin" />
          </div>
          <h3 className="text-xl font-bold text-slate-900 capitalize">
            {jobStatus.status === 'running' ? 'Refining Dataset...' : jobStatus.status}
          </h3>
          <p className="text-slate-500 mt-2 font-medium">{jobStatus.message}</p>
          
          <div className="mt-8 bg-slate-50 p-6 rounded-2xl border border-slate-100">
            <div className="flex justify-between text-sm mb-3">
              <span className="text-slate-500 font-semibold uppercase tracking-wider text-xs">Progress</span>
              <span className="text-slate-900 font-bold">{jobStatus.progress}%</span>
            </div>
            <div className="w-full bg-slate-200 rounded-full h-2 overflow-hidden">
              <div 
                className="bg-indigo-500 h-full rounded-full transition-all duration-500"
                style={{ width: `${jobStatus.progress}%` }}
              ></div>
            </div>
          </div>
        </div>
      )}

      {history.length > 0 && (
        <div className="space-y-8">
          <div className="bg-white border border-slate-200 rounded-3xl overflow-hidden shadow-sm">
            <div className="p-6 border-b border-slate-200 bg-slate-50/50">
              <h3 className="text-lg font-bold text-slate-900">Adaptive Decision Graph</h3>
            </div>
            <div className="p-8 relative">
              <div className="absolute left-12 top-8 bottom-8 w-0.5 bg-slate-200 -z-10"></div>
              
              <div className="space-y-6">
                {history.map((h, i) => (
                  <div key={i} className="flex relative">
                    <div className="mr-6 z-10 pt-4">
                      <div className={`w-10 h-10 rounded-full flex items-center justify-center font-bold shadow-sm border-2 ${
                        h.status === 'baseline' ? 'bg-white border-slate-300 text-slate-500' :
                        h.status === 'accepted' ? 'bg-emerald-50 border-emerald-200 text-emerald-600' :
                        'bg-rose-50 border-rose-200 text-rose-600'
                      }`}>
                        v{h.version}
                      </div>
                    </div>
                    
                    <div className={`flex-1 p-6 rounded-2xl border shadow-sm transition-all ${
                      h.status === 'baseline' ? 'bg-white border-slate-200' :
                      h.status === 'accepted' ? 'bg-emerald-50/30 border-emerald-200' :
                      'bg-rose-50/30 border-rose-200'
                    }`}>
                      <div className="flex items-center justify-between mb-4">
                        <div className="flex items-center space-x-3">
                          <h4 className={`text-lg font-bold capitalize ${
                            h.status === 'baseline' ? 'text-slate-900' :
                            h.status === 'accepted' ? 'text-emerald-700' :
                            'text-rose-700'
                          }`}>
                            {h.status === 'baseline' ? 'Current Best (Baseline)' : 
                             h.status === 'accepted' ? 'New Best (Accepted)' : 'Candidate Rejected'}
                          </h4>
                          {h.strategy && (
                            <span className="px-3 py-1 bg-white border border-slate-200 rounded-full text-xs font-semibold text-slate-600 shadow-sm">
                              {h.strategy.replace(/_/g, ' ')}
                            </span>
                          )}
                        </div>
                      </div>
                      
                      <div className="grid grid-cols-3 gap-4">
                        <div className="bg-white p-4 rounded-xl border border-slate-100 shadow-sm">
                          <span className="text-slate-500 text-xs font-semibold uppercase tracking-wider block mb-1">Quality</span>
                          <span className="text-indigo-600 font-bold text-xl">
                            {(h.quality.overall_score * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="bg-white p-4 rounded-xl border border-slate-100 shadow-sm">
                          <span className="text-slate-500 text-xs font-semibold uppercase tracking-wider block mb-1">Privacy Risk</span>
                          <span className="text-amber-500 font-bold text-xl">
                            {(h.privacy.exact_overlap_rate * 100).toFixed(4)}%
                          </span>
                        </div>
                        <div className="bg-white p-4 rounded-xl border border-slate-100 shadow-sm">
                          <span className="text-slate-500 text-xs font-semibold uppercase tracking-wider block mb-1">Gate</span>
                          <span className={`font-bold text-xl ${
                            h.privacy.privacy_gate === 'PASS' ? 'text-emerald-500' : 'text-rose-500'
                          }`}>
                            {h.privacy.privacy_gate}
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
          
          <div className="flex justify-end pt-2">
            <button 
              onClick={() => router.push('/release')}
              className="px-8 py-4 bg-slate-900 hover:bg-slate-800 text-white rounded-xl font-medium transition-all shadow-md shadow-slate-900/10 flex items-center space-x-2"
            >
              <span>View Final Release</span>
              <ArrowRight className="w-5 h-5" />
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
