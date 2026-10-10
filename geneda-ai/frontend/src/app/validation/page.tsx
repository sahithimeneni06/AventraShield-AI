'use client'

import { useState, useEffect, useRef } from 'react'
import { useRouter } from 'next/navigation'
import { ShieldCheck, Activity, AlertCircle, Loader2, CheckCircle2 } from 'lucide-react'
import { apiClient } from '@/lib/api'

export default function ValidationPage() {
  const router = useRouter()
  const [projectId, setProjectId] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  
  const [privacyReport, setPrivacyReport] = useState<any>(null)
  const [qualityReport, setQualityReport] = useState<any>(null)

  const [privacyJobStatus, setPrivacyJobStatus] = useState<any>(null)
  const [qualityJobStatus, setQualityJobStatus] = useState<any>(null)
  
  const pollingRef = useRef<NodeJS.Timeout | null>(null)

  useEffect(() => {
    const id = localStorage.getItem('geneda_project_id')
    if (id) {
      setProjectId(id)
      checkProjectState(id)
    } else {
      router.push('/upload')
    }
    
    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current)
    }
  }, [router])

  const checkProjectState = async (id: string) => {
    try {
      const projRes = await apiClient.get(`/projects/${id}`);
      const state = projRes.data?.data?.state;
      
      // If the project state indicates validation has completed, fetch reports
      if (state && ['PRIVACY_VALIDATED', 'QUALITY_VALIDATED', 'REFINING', 'COMPLETED'].includes(state)) {
        const [privRes, qualRes] = await Promise.all([
          apiClient.get(`/projects/${id}/privacy`).catch(() => null),
          apiClient.get(`/projects/${id}/quality`).catch(() => null)
        ])
        
        if (privRes?.data?.data) setPrivacyReport(privRes.data.data)
        if (qualRes?.data?.data) setQualityReport(qualRes.data.data)
      }
    } catch (e: any) {
      if (e?.code === 'PROJECT_NOT_FOUND') {
        localStorage.removeItem('geneda_project_id')
        router.push('/upload')
      }
    }
  }

  const pollJobs = async (pId: string, privJid: string, qualJid: string) => {
    try {
      const [privRes, qualRes] = await Promise.all([
        apiClient.get(`/jobs/${privJid}`).catch(() => null),
        apiClient.get(`/jobs/${qualJid}`).catch(() => null)
      ])
      
      let pJob = privRes?.data?.data
      let qJob = qualRes?.data?.data
      
      if (pJob) setPrivacyJobStatus(pJob)
      if (qJob) setQualityJobStatus(qJob)
      
      const pDone = !pJob || pJob.status === 'completed' || pJob.status === 'failed'
      const qDone = !qJob || qJob.status === 'completed' || qJob.status === 'failed'
      
      if (pDone && qDone) {
        if (pollingRef.current) clearInterval(pollingRef.current)
        setLoading(false)
        
        if (pJob?.status === 'failed' || qJob?.status === 'failed') {
          setError(pJob?.error || qJob?.error || 'Validation job failed')
        } else {
          checkProjectState(pId) // Fetch final reports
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

  const runValidation = async () => {
    if (!projectId) return
    setLoading(true)
    setError(null)
    setPrivacyJobStatus(null)
    setQualityJobStatus(null)
    
    try {
      const [privRes, qualRes] = await Promise.all([
        apiClient.post(`/projects/${projectId}/privacy`),
        apiClient.post(`/projects/${projectId}/quality`)
      ])
      
      const privJobId = privRes.data.data.job_id
      const qualJobId = qualRes.data.data.job_id
      
      // Start polling both jobs
      pollingRef.current = setInterval(() => pollJobs(projectId, privJobId, qualJobId), 2000)
    } catch (err: any) {
      setError(err.message || 'Failed to start validation')
      setLoading(false)
    }
  }

  if (!projectId) return null

  const renderReleaseEligibility = () => {
    if (!privacyReport || !qualityReport) return null;
    
    const isPrivacyPass = privacyReport.privacy_gate === 'PASS';
    const isStructuralPass = qualityReport.structural_score === 1.0;
    const isRelationshipPass = (qualityReport.relationship_score || 1.0) >= 0.8;
    const isQualityPass = (qualityReport.overall_score || 0) >= 0.7;
    
    if (isPrivacyPass && isStructuralPass && isRelationshipPass && isQualityPass) {
      return <span className="px-4 py-1.5 rounded-full text-sm font-bold bg-emerald-50 text-emerald-600 border border-emerald-200">PASS</span>;
    } else if (!isPrivacyPass || !isStructuralPass) {
      return <span className="px-4 py-1.5 rounded-full text-sm font-bold bg-rose-50 text-rose-600 border border-rose-200">FAIL</span>;
    } else {
      return <span className="px-4 py-1.5 rounded-full text-sm font-bold bg-amber-50 text-amber-600 border border-amber-200">REVIEW</span>;
    }
  }

  const showResults = privacyReport && qualityReport;
  const isRunning = privacyJobStatus || qualityJobStatus;

  return (
    <div className="max-w-5xl mx-auto space-y-8 animate-in fade-in duration-500 pb-12">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-3xl font-bold tracking-tight text-slate-900">Synthetic Validation</h2>
          <p className="text-slate-500 mt-2">Comprehensive evaluation of privacy risks and statistical quality.</p>
        </div>
        {!showResults && !isRunning && (
          <button 
            onClick={runValidation}
            disabled={loading}
            className="px-6 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl font-medium transition-all flex items-center space-x-2 disabled:opacity-50 shadow-md shadow-indigo-600/20"
          >
            {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : <ShieldCheck className="w-5 h-5" />}
            <span>{loading ? 'Starting...' : 'Run Validation'}</span>
          </button>
        )}
      </div>

      {error && (
        <div className="p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-center space-x-3 text-rose-700 shadow-sm">
          <AlertCircle className="w-5 h-5 flex-shrink-0" />
          <p className="font-medium">{error}</p>
        </div>
      )}
      
      {isRunning && !showResults && (
        <div className="grid grid-cols-2 gap-8">
          {/* Privacy Job Status */}
          <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm">
            <div className="text-center mb-6">
              <div className={`w-16 h-16 rounded-2xl flex items-center justify-center mx-auto mb-4 ${
                !privacyJobStatus ? 'bg-slate-50 text-slate-400' :
                privacyJobStatus.status === 'running' ? 'bg-indigo-50 text-indigo-500' :
                privacyJobStatus.status === 'completed' ? 'bg-emerald-50 text-emerald-500' :
                'bg-rose-50 text-rose-500'
              }`}>
                {!privacyJobStatus && <Loader2 className="w-8 h-8 animate-spin opacity-50" />}
                {privacyJobStatus?.status === 'running' && <Loader2 className="w-8 h-8 animate-spin" />}
                {privacyJobStatus?.status === 'completed' && <ShieldCheck className="w-8 h-8" />}
                {privacyJobStatus?.status === 'failed' && <AlertCircle className="w-8 h-8" />}
              </div>
              <h3 className="text-xl font-bold text-slate-900 tracking-tight">Privacy Check</h3>
              <p className="text-slate-500 text-sm mt-1">{privacyJobStatus?.message || 'Queued...'}</p>
            </div>
            
            <div className="bg-slate-50 p-4 rounded-xl border border-slate-100">
              <div className="flex justify-between text-xs mb-2">
                <span className="text-slate-500 font-medium uppercase tracking-wide">Progress</span>
                <span className="text-slate-900 font-bold">{privacyJobStatus?.progress || 0}%</span>
              </div>
              <div className="w-full bg-slate-200 rounded-full h-1.5 overflow-hidden">
                <div 
                  className={`h-full rounded-full transition-all duration-500 ${
                    privacyJobStatus?.status === 'failed' ? 'bg-rose-500' : 
                    privacyJobStatus?.status === 'completed' ? 'bg-emerald-500' : 'bg-indigo-500'
                  }`}
                  style={{ width: `${privacyJobStatus?.progress || 0}%` }}
                ></div>
              </div>
            </div>
          </div>
          
          {/* Quality Job Status */}
          <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm">
            <div className="text-center mb-6">
              <div className={`w-16 h-16 rounded-2xl flex items-center justify-center mx-auto mb-4 ${
                !qualityJobStatus ? 'bg-slate-50 text-slate-400' :
                qualityJobStatus.status === 'running' ? 'bg-indigo-50 text-indigo-500' :
                qualityJobStatus.status === 'completed' ? 'bg-emerald-50 text-emerald-500' :
                'bg-rose-50 text-rose-500'
              }`}>
                {!qualityJobStatus && <Loader2 className="w-8 h-8 animate-spin opacity-50" />}
                {qualityJobStatus?.status === 'running' && <Loader2 className="w-8 h-8 animate-spin" />}
                {qualityJobStatus?.status === 'completed' && <Activity className="w-8 h-8" />}
                {qualityJobStatus?.status === 'failed' && <AlertCircle className="w-8 h-8" />}
              </div>
              <h3 className="text-xl font-bold text-slate-900 tracking-tight">Quality Check</h3>
              <p className="text-slate-500 text-sm mt-1">{qualityJobStatus?.message || 'Queued...'}</p>
            </div>
            
            <div className="bg-slate-50 p-4 rounded-xl border border-slate-100">
              <div className="flex justify-between text-xs mb-2">
                <span className="text-slate-500 font-medium uppercase tracking-wide">Progress</span>
                <span className="text-slate-900 font-bold">{qualityJobStatus?.progress || 0}%</span>
              </div>
              <div className="w-full bg-slate-200 rounded-full h-1.5 overflow-hidden">
                <div 
                  className={`h-full rounded-full transition-all duration-500 ${
                    qualityJobStatus?.status === 'failed' ? 'bg-rose-500' : 
                    qualityJobStatus?.status === 'completed' ? 'bg-emerald-500' : 'bg-indigo-500'
                  }`}
                  style={{ width: `${qualityJobStatus?.progress || 0}%` }}
                ></div>
              </div>
            </div>
          </div>
        </div>
      )}

      {showResults && (
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-3xl shadow-sm overflow-hidden flex flex-col">
            <div className="p-8 border-b border-slate-200 flex justify-between items-center bg-slate-50/50">
               <div className="flex items-center space-x-4">
                  <div className="w-12 h-12 bg-indigo-100 rounded-xl flex items-center justify-center">
                    <CheckCircle2 className="w-6 h-6 text-indigo-600" />
                  </div>
                  <div>
                    <h3 className="text-xl font-bold text-slate-900">Validation Results</h3>
                    <p className="text-slate-500 text-sm">Review the detailed assessment</p>
                  </div>
               </div>
               <div className="flex items-center space-x-3">
                  <span className="text-slate-500 font-medium uppercase tracking-wider text-xs">Release Eligibility</span>
                  {renderReleaseEligibility()}
               </div>
            </div>
            
            <div className="p-8 grid grid-cols-2 gap-10">
              {/* Privacy Results */}
              <div className="space-y-6">
                <div className="flex items-center space-x-3 mb-2">
                   <ShieldCheck className="w-5 h-5 text-slate-700" />
                   <h4 className="font-bold text-slate-900">Privacy Metrics</h4>
                </div>
                
                <div className="grid grid-cols-2 gap-4">
                  <div className="p-4 bg-slate-50 rounded-2xl border border-slate-100 text-center flex flex-col justify-center">
                    <p className="text-slate-500 text-[11px] font-bold uppercase tracking-wider mb-1">Privacy Gate</p>
                    <div className={`text-xl font-black tracking-tight ${
                      privacyReport.privacy_gate === 'PASS' ? 'text-emerald-600' : 'text-amber-600'
                    }`}>
                      {privacyReport.privacy_gate}
                    </div>
                  </div>
                  <div className="p-4 bg-slate-50 rounded-2xl border border-slate-100 text-center flex flex-col justify-center">
                    <p className="text-slate-500 text-[11px] font-bold uppercase tracking-wider mb-1">Risk Level</p>
                    <div className={`text-xl font-black tracking-tight ${
                      privacyReport.risk_level === 'Low' ? 'text-emerald-600' : 'text-amber-600'
                    }`}>
                      {privacyReport.risk_level}
                    </div>
                  </div>
                </div>
                
                <div className="p-5 bg-slate-50 rounded-2xl border border-slate-100">
                  <div className="flex justify-between items-center mb-3">
                    <span className="text-slate-600 text-sm font-medium">Exact Overlap Rate</span>
                    <span className="text-slate-900 font-bold">{(privacyReport.exact_overlap_rate * 100).toFixed(4)}%</span>
                  </div>
                  <div className="w-full bg-slate-200 rounded-full h-1.5">
                    <div className="bg-indigo-500 h-full rounded-full" style={{ width: `${Math.min(privacyReport.exact_overlap_rate * 100 * 10, 100)}%` }}></div>
                  </div>
                </div>
              </div>
              
              {/* Quality Results */}
              <div className="space-y-6">
                 <div className="flex items-center space-x-3 mb-2">
                   <Activity className="w-5 h-5 text-slate-700" />
                   <h4 className="font-bold text-slate-900">Quality Metrics</h4>
                </div>
                
                <div className="p-5 bg-slate-50 rounded-2xl border border-slate-100 flex items-center justify-between">
                   <span className="text-slate-600 text-sm font-medium">Overall Quality Score</span>
                   <div className="text-2xl font-black tracking-tight text-indigo-600">
                     {(qualityReport.overall_score * 100).toFixed(1)}<span className="text-lg text-indigo-400">%</span>
                   </div>
                </div>
                
                <div className="space-y-4 p-5 bg-slate-50 rounded-2xl border border-slate-100">
                  <div>
                    <div className="flex justify-between items-center mb-2">
                      <span className="text-slate-600 text-xs font-medium">Statistical Fidelity</span>
                      <span className="text-slate-900 text-xs font-bold">{((qualityReport.marginal_score || qualityReport.overall_score) * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-slate-200 rounded-full h-1.5">
                      <div className="bg-indigo-400 h-full rounded-full" style={{ width: `${(qualityReport.marginal_score || qualityReport.overall_score) * 100}%` }}></div>
                    </div>
                  </div>
                  
                  <div>
                    <div className="flex justify-between items-center mb-2">
                      <span className="text-slate-600 text-xs font-medium">Relationship Fidelity</span>
                      <span className="text-slate-900 text-xs font-bold">{((qualityReport.relationship_score || 1.0) * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-slate-200 rounded-full h-1.5">
                      <div className="bg-indigo-500 h-full rounded-full" style={{ width: `${(qualityReport.relationship_score || 1.0) * 100}%` }}></div>
                    </div>
                  </div>
                  
                  <div className="flex justify-between items-center pt-3 border-t border-slate-200">
                    <span className="text-slate-600 text-xs font-medium">Structural Integrity</span>
                    <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider ${
                      qualityReport.structural_score === 1.0 ? 'bg-emerald-100 text-emerald-700' : 'bg-rose-100 text-rose-700'
                    }`}>
                      {qualityReport.structural_score === 1.0 ? 'Pass' : 'Fail'}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>
          
          <div className="flex justify-end pt-2">
            <button 
              onClick={() => router.push('/refinement')}
              className="px-6 py-3 bg-slate-900 hover:bg-slate-800 text-white rounded-xl font-medium transition-all shadow-md shadow-slate-900/10 flex items-center space-x-2"
            >
              <span>Continue to Refinement</span>
              <span className="text-slate-400">→</span>
            </button>
          </div>
        </div>
      )}
      
      {!showResults && !isRunning && !loading && !error && (
        <div className="bg-white border border-slate-200 rounded-3xl p-16 text-center shadow-sm">
          <div className="w-20 h-20 bg-indigo-50 rounded-2xl flex items-center justify-center mx-auto mb-6">
            <ShieldCheck className="w-10 h-10 text-indigo-500" />
          </div>
          <h3 className="text-xl font-bold text-slate-900">Validation Required</h3>
          <p className="text-slate-500 mt-2 max-w-sm mx-auto">Run the validation suite to evaluate privacy risks and statistical quality of your generated dataset.</p>
        </div>
      )}
    </div>
  )
}
