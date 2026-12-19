'use client'

import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { BarChart2, CheckCircle2, AlertCircle, Loader2 } from 'lucide-react'
import { apiClient } from '@/lib/api'

export default function ProfilingPage() {
  const router = useRouter()
  const [projectId, setProjectId] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [report, setReport] = useState<any>(null)

  useEffect(() => {
    const id = localStorage.getItem('geneda_project_id')
    if (id) {
      setProjectId(id)
      // Check if already profiled
      fetchReport(id)
    } else {
      router.push('/generation')
    }
  }, [router])

  const fetchReport = async (id: string) => {
    try {
      const res = await apiClient.get(`/projects/${id}/profile`)
      if (res.data.data) {
        setReport(res.data.data)
      }
    } catch (e) {
      // Not profiled yet, which is fine.
    }
  }

  const handleRunProfiling = async () => {
    if (!projectId) return
    setLoading(true)
    setError(null)

    try {
      const response = await apiClient.post(`/projects/${projectId}/profile`)
      setReport(response.data.data)
    } catch (err: any) {
      setError(err.message || 'Failed to run profiling')
    } finally {
      setLoading(false)
    }
  }

  if (!projectId) return null

  return (
    <div className="max-w-5xl mx-auto space-y-8 animate-in fade-in duration-500">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-3xl font-bold tracking-tight text-slate-900">Dataset Profiling</h2>
          <p className="text-slate-500 mt-2">Analyze columns, distributions, and missing values.</p>
        </div>
        {!report && (
          <button 
            onClick={handleRunProfiling}
            disabled={loading}
            className="px-6 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl font-medium transition-colors flex items-center space-x-2 disabled:opacity-50 shadow-md shadow-indigo-600/20"
          >
            {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : <BarChart2 className="w-5 h-5" />}
            <span>{loading ? 'Analyzing...' : 'Run Profiling'}</span>
          </button>
        )}
      </div>

      {error && (
        <div className="p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-center space-x-3 text-rose-700 shadow-sm">
          <AlertCircle className="w-5 h-5 flex-shrink-0" />
          <p className="font-medium">{error}</p>
        </div>
      )}

      {report && (
        <div className="space-y-6">
          <div className="grid grid-cols-3 gap-6">
            <div className="bg-white border border-slate-200 p-6 rounded-2xl shadow-sm">
              <h4 className="text-slate-500 text-sm font-medium mb-1 uppercase tracking-wider">Total Rows</h4>
              <p className="text-3xl font-bold text-slate-900">{report.total_rows}</p>
            </div>
            <div className="bg-white border border-slate-200 p-6 rounded-2xl shadow-sm">
              <h4 className="text-slate-500 text-sm font-medium mb-1 uppercase tracking-wider">Total Columns</h4>
              <p className="text-3xl font-bold text-slate-900">{report.total_columns}</p>
            </div>
            <div className="bg-white border border-slate-200 p-6 rounded-2xl shadow-sm">
              <h4 className="text-slate-500 text-sm font-medium mb-1 uppercase tracking-wider">Memory Usage</h4>
              <p className="text-3xl font-bold text-slate-900">{report.memory_usage?.toFixed(2)} MB</p>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-2xl overflow-hidden shadow-sm">
            <div className="p-6 border-b border-slate-200 bg-slate-50/50">
              <h3 className="text-lg font-semibold text-slate-900">Column Analysis</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-50 text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="p-4 font-semibold uppercase tracking-wider text-xs">Column Name</th>
                    <th className="p-4 font-semibold uppercase tracking-wider text-xs">Type</th>
                    <th className="p-4 font-semibold uppercase tracking-wider text-xs">Missing</th>
                    <th className="p-4 font-semibold uppercase tracking-wider text-xs">Unique</th>
                    <th className="p-4 font-semibold uppercase tracking-wider text-xs">Mean (Num)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {report.columns?.map((col: any, i: number) => (
                    <tr key={i} className="hover:bg-slate-50/80 transition-colors">
                      <td className="p-4 font-medium text-slate-900">{col.name}</td>
                      <td className="p-4 text-slate-600">
                        <span className="px-2.5 py-1 bg-slate-100 border border-slate-200 rounded-md text-xs font-medium text-slate-700">{col.type}</span>
                      </td>
                      <td className="p-4">
                        <span className={col.missing_count > 0 ? 'text-amber-600 font-medium' : 'text-emerald-600 font-medium'}>
                          {col.missing_count} ({col.missing_percentage.toFixed(1)}%)
                        </span>
                      </td>
                      <td className="p-4 text-slate-700 font-medium">{col.unique_count}</td>
                      <td className="p-4 text-slate-500">{col.mean !== undefined ? col.mean.toFixed(2) : '-'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          
          <div className="flex justify-end pt-4">
            <button 
              onClick={() => router.push('/generation')}
              className="px-6 py-3 bg-slate-900 hover:bg-slate-800 text-white rounded-xl font-medium transition-all shadow-md shadow-slate-900/10"
            >
              Continue to Generation →
            </button>
          </div>
        </div>
      )}
      
      {!report && !loading && !error && (
        <div className="bg-white border border-slate-200 rounded-3xl p-16 text-center shadow-sm">
          <div className="w-20 h-20 bg-indigo-50 rounded-2xl flex items-center justify-center mx-auto mb-6">
            <BarChart2 className="w-10 h-10 text-indigo-500" />
          </div>
          <h3 className="text-xl font-bold text-slate-900">Ready to Profile</h3>
          <p className="text-slate-500 mt-2 max-w-sm mx-auto">Click Run Profiling to analyze the uploaded dataset and discover relationships.</p>
        </div>
      )}
    </div>
  )
}
