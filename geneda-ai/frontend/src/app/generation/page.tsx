'use client'

import { useState, useEffect, useRef, Suspense } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { Play, Loader2, CheckCircle2, AlertCircle, FileText, Database, ShieldCheck, Activity, Download, GitBranch } from 'lucide-react'
import { apiClient, API_URL } from '@/lib/api'

const safeNumber = (value: any, fallback = 0) => {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
};

type ProjectId = string;
type JobId = string;
type DatasetId = string;

interface NormalizedFinalResult {
  jobId: JobId;
  datasetId: DatasetId;
  generationMode: string;
  selectedGenerator: string;
  generator: string;
  rows: number;
  columns: string[];
  preview: Record<string, any>[];
  metrics: {
    structural_validity?: number;
    constraint_fidelity?: number;
    distribution_fidelity?: number;
    relationship_fidelity?: number;
    privacy_gate?: string;
    overall_quality?: number;
    ml_utility?: any;
    [key: string]: any;
  };
  candidateResults: Array<{
    generator: string;
    generator_name?: string;
    status: string;
    error_code?: string;
    error_message?: string;
    generation_time_seconds?: number;
    generation_time_sec?: number;
    fidelity_metrics?: any;
  }>;
  release: {
    eligible: boolean;
    reason?: string;
  };
  lineage: {
    dataset_hash?: string;
    [key: string]: any;
  };
  job_id: JobId;
  dataset_id: DatasetId;
  generation_mode: string;
  selected_generator: string;
  candidate_results: any[];
  dataset?: {
    filename?: string;
  };
}

function normalizeFinalResult(apiResponse: any): NormalizedFinalResult {
  const data = apiResponse?.data || apiResponse || {};
  const jobId = data.job_id || data.jobId || '';
  const datasetId = data.dataset_id || data.datasetId || `txtsyn_${jobId}`;
  const generationMode = data.generation_mode || data.generationMode || 'SPECIFICATION_DRIVEN';
  const selectedGenerator = data.selected_generator || data.generator || data.selectedGenerator || 'Statistical_DomainPrior';
  const rows = data.rows ?? (Array.isArray(data.preview) ? data.preview.length : 0);
  const columns = Array.isArray(data.columns) ? data.columns : (data.preview && data.preview.length > 0 ? Object.keys(data.preview[0]) : []);
  const preview = Array.isArray(data.preview) ? data.preview : [];
  const metrics = data.metrics || {};
  const candidateResults = Array.isArray(data.candidate_results) ? data.candidate_results : (Array.isArray(data.candidateResults) ? data.candidateResults : []);
  const release = data.release || { eligible: false, reason: '' };
  const lineage = data.lineage || { dataset_hash: data.dataset_hash || '' };

  return {
    jobId,
    datasetId,
    generationMode,
    selectedGenerator,
    generator: selectedGenerator,
    rows,
    columns,
    preview,
    metrics,
    candidateResults,
    release,
    lineage,
    job_id: jobId,
    dataset_id: datasetId,
    generation_mode: generationMode,
    selected_generator: selectedGenerator,
    candidate_results: candidateResults,
    dataset: {
      filename: `${datasetId}.csv`
    }
  };
}

function GenerationContent() {
  const router = useRouter()
  const searchParams = useSearchParams()
  
  const [projectId, setProjectId] = useState<string | null>(null)
  const [mode, setMode] = useState<'data' | 'text' | 'text_ref'>('data')
  
  const [objective, setObjective] = useState('General Synthesis')
  const [dataRows, setDataRows] = useState(1000)
  
  const [textRequest, setTextRequest] = useState('')
  const [textRows, setTextRows] = useState(1000)
  
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [jobId, setJobId] = useState<string | null>(null)
  const [jobStatus, setJobStatus] = useState<any>(null)
  
  const [referenceFile, setReferenceFile] = useState<File | null>(null)
  const [referenceDatasetId, setReferenceDatasetId] = useState<string | null>(null)
  const [isUploading, setIsUploading] = useState(false)
  const [uploadSuccess, setUploadSuccess] = useState(false)
  
  const [finalData, setFinalData] = useState<any>(null)
  const [preview, setPreview] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  
  const [elapsedTime, setElapsedTime] = useState(0)
  const [health, setHealth] = useState<any>(null)
  
  const pollingRef = useRef<NodeJS.Timeout | null>(null)
  const timerRef = useRef<NodeJS.Timeout | null>(null)
  
  // Track submission lock
  const isSubmitting = useRef(false)
  const activeJobIdRef = useRef<string | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)
  const jobStartTimeRef = useRef<number>(0)

  const resetGenerationState = () => {
    if (pollingRef.current) clearInterval(pollingRef.current)
    if (timerRef.current) clearInterval(timerRef.current)
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
    abortControllerRef.current = new AbortController()
    
    activeJobIdRef.current = null
    setJobId(null)
    setJobStatus(null)
    setFinalData(null)
    setPreview(null)
    setHistory([])
    setError(null)
    setElapsedTime(0)
    setLoading(false)
  }

  useEffect(() => {
    let timeoutId: NodeJS.Timeout
    let retryCount = 0
    let isSubscribed = true
    const maxRetries = 5

    const checkHealth = async () => {
      if (!isSubscribed) return
      
      try {
        const res = await apiClient.get('/text-to-synthetic/ready')
        if (isSubscribed) setHealth(res.data)
      } catch (err) {
        if (!isSubscribed) return
        retryCount++
        if (retryCount <= maxRetries) {
          const backoff = Math.min(1000 * Math.pow(2, retryCount), 10000)
          timeoutId = setTimeout(checkHealth, backoff)
        } else {
          setHealth({ status: 'error', message: 'Backend unavailable' })
        }
      }
    }

    checkHealth()

    const id = localStorage.getItem('geneda_project_id')
    const queryMode = searchParams.get('mode')
    
    if (queryMode === 'text') {
      setMode('text')
    } else if (id) {
      setProjectId(id)
      checkProjectState(id)
    } else {
      setMode('text')
    }
    
    return () => {
      isSubscribed = false
      if (timeoutId) clearTimeout(timeoutId)
      if (pollingRef.current) clearInterval(pollingRef.current)
      if (timerRef.current) clearInterval(timerRef.current)
    }
  }, [router, searchParams])

  const checkProjectState = async (id: string) => {
    try {
      const res = await apiClient.get(`/projects/${id}`)
      const state = res.data.data.state
      const genMode = res.data.data.generation_mode
      const latestJobId = res.data.data.latest_job_id
      
      if (genMode === 'TEXT_TO_SYNTHETIC') setMode('text')
      
      if (state === 'COMPLETED' || state === 'PRIVACY_VALIDATED' || state === 'QUALITY_VALIDATED' || state === 'REFINING') {
        if (genMode === 'TEXT_TO_SYNTHETIC') {
          if (latestJobId) {
            setJobId(latestJobId)
            fetchFinalResults(id, latestJobId)
          } else {
            setJobStatus({ status: 'completed', progress: 100, message: 'Generation already completed.' })
          }
        } else {
          setJobStatus({ status: 'completed', progress: 100, message: 'Generation already completed.' })
        }
      }
    } catch (e: any) {
      if (e?.code === 'PROJECT_NOT_FOUND') {
        localStorage.removeItem('geneda_project_id')
        if (mode === 'data') router.push('/upload')
      }
    }
  }
  
  const fetchFinalResults = async (id: ProjectId, currentJobId: JobId) => {
    try {
      console.log(`[FINAL DATASET FETCH] projectId=${id} datasetId=txtsyn_${currentJobId} jobId=${currentJobId} url=/jobs/${currentJobId}/result`);
      console.log(`[FINAL RESULT REQUEST] job_id=${currentJobId} url=/jobs/${currentJobId}/result`);
      
      const jobResultRes = await apiClient.get(`/jobs/${currentJobId}/result`, { signal: abortControllerRef.current?.signal });
      if (jobResultRes.data?.data) {
        const raw = jobResultRes.data.data;
        console.log(`[FINAL RESULT ROUTE] job_id=${currentJobId} status=200`, raw);
        console.log(`[FINAL RESULT] received`);
        const normalized = normalizeFinalResult(raw);
        setFinalData(normalized);
        if (normalized.preview && normalized.preview.length > 0) {
          setPreview({ success: true, preview: normalized.preview, columns: normalized.columns, rows: normalized.rows });
        }
        setJobStatus({ status: 'completed', progress: 100, message: 'Completed' });
        return;
      }
    } catch (err: any) {
      console.warn("[FINAL RESULT] /jobs/<id>/result error", err?.message);
    }
  }

  const startTimer = () => {
    if (timerRef.current) clearInterval(timerRef.current)
    setElapsedTime(0)
    jobStartTimeRef.current = Date.now()
    timerRef.current = setInterval(() => {
      setElapsedTime((Date.now() - jobStartTimeRef.current) / 1000)
    }, 100)
  }

  const stopTimer = () => {
    if (timerRef.current) clearInterval(timerRef.current)
  }

  const handleReferenceUpload = async (file: File) => {
    if (!file) return
    setIsUploading(true)
    setError(null)
    setUploadSuccess(false)
    const formData = new FormData()
    formData.append('file', file)
    try {
      const response = await apiClient.post('/datasets/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      setReferenceDatasetId(response.data.data.project_id)
      setUploadSuccess(true)
    } catch (err: any) {
      setError(err.message || 'Failed to upload reference dataset')
    } finally {
      setIsUploading(false)
    }
  }

  const handleGenerate = async () => {
    if (isSubmitting.current) return
    isSubmitting.current = true
    
    resetGenerationState()
    setLoading(true)

    try {
      if (mode === 'data') {
        if (!projectId) throw new Error("No project selected.")
        const response = await apiClient.post(`/projects/${projectId}/generate`, {
          objective,
          rows: dataRows
        })
        const newJobId = response.data.data.job_id
        activeJobIdRef.current = newJobId
        setJobId(newJobId)
        
        // Fetch first state immediately before starting timer
        await pollJob(projectId, newJobId, 'data')
        startTimer()
        pollingRef.current = setInterval(() => pollJob(projectId, newJobId, 'data'), 2000)
      } else {
        const normalizedPrompt = textRequest.trim()
        if (!normalizedPrompt) {
          throw new Error("Please enter a dataset description.")
        }
        
        const response = await apiClient.post(`/text-to-synthetic/start`, {
          prompt: normalizedPrompt,
          row_count: safeNumber(textRows, 1000),
          reference_dataset_id: mode === 'text_ref' ? referenceDatasetId : null
        })
        const newJobId = response.data.data.job_id
        const newProjectId = response.data.data.project_id
        activeJobIdRef.current = newJobId
        setJobId(newJobId)
        
        localStorage.setItem('geneda_project_id', newProjectId)
        setProjectId(newProjectId)
        
        // Fetch first state immediately before starting timer
        await pollJob(newProjectId, newJobId, 'text')
        startTimer()
        
        if (pollingRef.current) clearInterval(pollingRef.current)
        pollingRef.current = setInterval(() => pollJob(newProjectId, newJobId, 'text'), 2000)
      }
    } catch (err: any) {
      setError(err.message || 'Failed to start generation')
      setLoading(false)
      stopTimer()
      isSubmitting.current = false
    }
  }

  const pollJob = async (pId: string, jId: string, currentMode: 'data' | 'text') => {
    if (activeJobIdRef.current !== jId) return
    try {
      const res = await apiClient.get(`/jobs/${jId}`, { signal: abortControllerRef.current?.signal })
      if (activeJobIdRef.current !== jId) return
      console.log(`[POLL] job_id=${res.data.data.job_id} status=${res.data.data.status} stage=${res.data.data.stage} progress=${res.data.data.progress}`)
      const job = res.data.data;
      if (job.status === 'failed' && job.stage === 'completed') {
        console.error("[JOB] INVALID TERMINAL STATE", res.data);
      }
      
      setJobStatus(job)
      
      if (job.status === 'completed' || job.status === 'failed') {
        if (pollingRef.current) clearInterval(pollingRef.current)
        stopTimer()
        setLoading(false)
        isSubmitting.current = false
        
        if (job.status === 'completed' && currentMode === 'text') {
           fetchFinalResults(pId, jId)
        }
      }
    } catch (err: any) {
      if (err?.code === 'JOB_NOT_FOUND' || err?.code === 'PROJECT_NOT_FOUND') {
        if (pollingRef.current) clearInterval(pollingRef.current)
        stopTimer()
        if (currentMode === 'data') {
            localStorage.removeItem('geneda_project_id')
            router.push('/upload')
        } else {
            setError("Job not found.")
            setLoading(false)
            isSubmitting.current = false
        }
      } else {
        // Handle Network Errors so we don't spin in Generating forever
        if (pollingRef.current) clearInterval(pollingRef.current)
        stopTimer()
        setJobStatus((prev: any) => ({
          ...prev,
          status: 'failed',
          stage: prev?.stage || 'queued',
          error_code: 'NETWORK_ERROR',
          error_message: 'Backend unavailable or network error',
          message: 'Connection lost'
        }))
        setError("Backend unavailable")
        setLoading(false)
        isSubmitting.current = false
      }
    }
  }

  const isCompleted = jobStatus?.status === 'completed'
  const showTextResult = isCompleted && mode === 'text' && finalData;

  interface PipelineStage {
    key: string;
    label: string;
    mergedInto?: string;
  }

  // New highly optimized pipeline structure for performance tracking
  const pipelineStages: PipelineStage[] = [
    { key: 'model_initialization', label: 'Model Initialization' },
    { key: 'dataset_planning', label: 'Dataset Planning' },
    { key: 'finalizing_strategy', label: 'Finalizing Strategy' },
    { key: 'synthetic_generation', label: 'Synthetic Generation' },
    { key: 'quality_privacy_validation', label: 'Quality & Privacy Validation' },
    { key: 'release', label: 'Release Evaluation' },
  ]
  
  // Exclude merged visual stages from rendering since they happen simultaneously
  const visualStages = pipelineStages.filter(s => !s.mergedInto)

  const getStageStatus = (stageKey: string) => {
    if (!jobStatus) return 'pending'
    if (jobStatus.status === 'completed') return 'completed'
    
    const stageIndex = pipelineStages.findIndex(s => s.key === stageKey)
    const currentStageIndex = pipelineStages.findIndex(s => s.key === jobStatus.stage)
    
    // If the job failed, it only failed at the current stage. Everything after is pending/blocked
    if (jobStatus.status === 'failed') {
      if (stageIndex < currentStageIndex) return 'completed'
      if (stageIndex === currentStageIndex) return 'failed'
      return 'pending'
    }
    
    if (stageKey === 'refinement' && jobStatus.stage === 'refinement') return 'running'
    if (currentStageIndex === -1) return jobStatus.status === 'queued' ? 'pending' : 'pending'
    if (stageIndex < currentStageIndex) return 'completed'
    if (stageIndex === currentStageIndex) return 'running'
    
    // For visual trickery, if current stage is merged, we display it based on its parent
    const stageObj = pipelineStages.find(s => s.key === stageKey)
    if (stageObj?.mergedInto) {
      const parentIndex = pipelineStages.findIndex(s => s.key === stageObj.mergedInto)
      if (currentStageIndex > parentIndex) return 'completed'
    }
    
    return 'pending'
  }

  return (
    <div className="max-w-6xl mx-auto space-y-8 animate-in fade-in duration-500 pb-20">
      {!showTextResult && (
        <>
          <div className="flex justify-between items-center">
            <div>
              <h2 className="text-3xl font-bold tracking-tight text-slate-900">Synthetic Generation</h2>
              <p className="text-slate-500 mt-2 max-w-2xl">
                {mode === 'data' 
                  ? 'Configure and generate your privacy-safe synthetic dataset.' 
                  : 'Describe the dataset you need in natural language. Provide an optional reference dataset for maximum high-fidelity realism.'}
              </p>
            </div>
            
            <div className="flex bg-slate-100 p-1 rounded-xl">
              <button 
                onClick={() => { resetGenerationState(); setMode('data'); }}
                disabled={loading || (mode === 'data' && isCompleted)}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition-all flex items-center space-x-2 ${
                  mode === 'data' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-700'
                }`}
              >
                <Database className="w-4 h-4" />
                <span>Data → Synthetic</span>
              </button>
              <button 
                onClick={() => { resetGenerationState(); setMode('text'); setReferenceFile(null); setReferenceDatasetId(null); setUploadSuccess(false); }}
                disabled={loading || (mode === 'text' && isCompleted)}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition-all flex items-center space-x-2 ${
                  mode === 'text' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-700'
                }`}
              >
                <FileText className="w-4 h-4" />
                <span>Text Only</span>
              </button>
              <button 
                onClick={() => { resetGenerationState(); setMode('text_ref'); }}
                disabled={loading || (mode === 'text_ref' && isCompleted)}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition-all flex items-center space-x-2 ${
                  mode === 'text_ref' ? 'bg-white text-slate-900 shadow-sm border border-indigo-200' : 'text-slate-500 hover:text-slate-700'
                }`}
              >
                <ShieldCheck className="w-4 h-4 text-indigo-500" />
                <span className="text-indigo-700 font-bold">Text + Reference</span>
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
            <div className="col-span-1 space-y-6">
              <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm relative">
                
                {health && mode === 'text' && (
                  <div className="absolute top-8 right-8 flex items-center space-x-2">
                    <span className="relative flex h-2.5 w-2.5">
                      <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${health.status === 'ready' ? 'bg-emerald-400' : 'bg-amber-400'}`}></span>
                      <span className={`relative inline-flex rounded-full h-2.5 w-2.5 ${health.status === 'ready' ? 'bg-emerald-500' : 'bg-amber-500'}`}></span>
                    </span>
                    <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">
                      {health.status === 'ready' ? 'LLM READY' : 'LLM WAKING'}
                    </span>
                  </div>
                )}
                
                <h3 className="text-lg font-semibold mb-6 text-slate-900">Configuration</h3>
                
                <div className="space-y-6">
                  {mode === 'data' ? (
                    <>
                      <div>
                        <label className="block text-sm font-semibold text-slate-700 mb-2">Objective</label>
                        <select 
                          value={objective}
                          onChange={(e) => setObjective(e.target.value)}
                          disabled={loading || isCompleted}
                          className="w-full bg-slate-50 border border-slate-200 rounded-xl px-4 py-3 text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 disabled:opacity-50 transition-all shadow-sm"
                        >
                          <option>General Synthesis</option>
                          <option>Analytics Optimization</option>
                          <option>Class Balancing</option>
                          <option>Stress Testing</option>
                        </select>
                      </div>
                      <div>
                        <label className="block text-sm font-semibold text-slate-700 mb-2">Target Rows</label>
                        <input 
                          type="number" 
                          value={dataRows}
                          onChange={(e) => setDataRows(safeNumber(e.target.value, 1000))}
                          disabled={loading || isCompleted}
                          className="w-full bg-slate-50 border border-slate-200 rounded-xl px-4 py-3 text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 disabled:opacity-50 transition-all shadow-sm"
                        />
                      </div>
                    </>
                  ) : (
                    <>
                      {mode === 'text_ref' && (
                        <div>
                          <label className="block text-sm font-semibold text-slate-700 mb-2">Reference Dataset (CSV)</label>
                          <div className="flex items-center space-x-2">
                            <input 
                              type="file" 
                              accept=".csv,.xlsx,.json"
                              onChange={(e) => {
                                if (e.target.files && e.target.files[0]) {
                                  setReferenceFile(e.target.files[0]);
                                  handleReferenceUpload(e.target.files[0]);
                                }
                              }}
                              disabled={loading || isCompleted || isUploading}
                              className="text-sm text-slate-500 file:mr-4 file:py-2 file:px-4 file:rounded-xl file:border-0 file:text-sm file:font-semibold file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100 transition-all cursor-pointer"
                            />
                          </div>
                          {isUploading && <p className="text-xs text-indigo-500 mt-2 flex items-center"><Loader2 className="w-3 h-3 animate-spin mr-1"/> Uploading...</p>}
                          {uploadSuccess && <p className="text-xs text-emerald-600 mt-2 font-medium flex items-center"><CheckCircle2 className="w-3 h-3 mr-1"/> Dataset uploaded & ready</p>}
                        </div>
                      )}
                      <div>
                        <label className="block text-sm font-semibold text-slate-700 mb-2">Dataset Prompt</label>
                        <textarea 
                          value={textRequest}
                          onChange={(e) => setTextRequest(e.target.value)}
                          disabled={loading || isCompleted}
                          placeholder="Generate 10,000 hospital appointment records with patient_id, doctor_id, department, appointment_date, appointment_time, reason_for_visit, status, age and gender..."
                          rows={8}
                          className="w-full bg-slate-50 border border-slate-200 rounded-xl px-4 py-3 text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 disabled:opacity-50 transition-all shadow-sm resize-none text-sm"
                        />
                      </div>
                      <div>
                        <label className="block text-sm font-semibold text-slate-700 mb-2">Target Rows</label>
                        <input 
                          type="number" 
                          value={textRows}
                          onChange={(e) => setTextRows(safeNumber(e.target.value, 1000))}
                          disabled={loading || isCompleted}
                          className="w-full bg-slate-50 border border-slate-200 rounded-xl px-4 py-3 text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 disabled:opacity-50 transition-all shadow-sm"
                        />
                      </div>
                    </>
                  )}
                  
                  <button 
                    onClick={handleGenerate}
                    disabled={loading || isCompleted || (mode === 'text' && !textRequest)}
                    className={`w-full py-3.5 rounded-xl font-medium flex items-center justify-center space-x-2 transition-all shadow-sm ${
                      loading || isCompleted || (mode === 'text' && !textRequest)
                        ? 'bg-indigo-50 text-indigo-400 cursor-not-allowed'
                        : 'bg-indigo-600 hover:bg-indigo-500 text-white shadow-indigo-600/20'
                    }`}
                  >
                    {loading ? (
                      <><Loader2 className="w-5 h-5 animate-spin" /><span>Generating...</span></>
                    ) : (
                      <><Play className="w-5 h-5 fill-current" /><span>Generate Dataset</span></>
                    )}
                  </button>
                </div>
              </div>
            </div>

            <div className="col-span-1 lg:col-span-2">
              <div className="bg-white border border-slate-200 rounded-3xl p-10 min-h-[550px] flex flex-col shadow-sm relative overflow-hidden">
                {!jobStatus && !error && (
                  <div className="text-center m-auto">
                    <div className="w-24 h-24 bg-slate-50 rounded-full flex items-center justify-center mx-auto mb-6">
                      {mode === 'data' ? <Database className="w-12 h-12 text-slate-400" /> : <FileText className="w-12 h-12 text-slate-400" />}
                    </div>
                    <h3 className="text-2xl font-bold text-slate-900">Engine Ready</h3>
                    <p className="text-slate-500 mt-2 max-w-sm mx-auto">
                      {mode === 'data' 
                        ? "Configure your generative objective and target rows, then click start."
                        : "Describe the dataset you want to generate. The planning stage will take roughly 3–5 seconds."}
                    </p>
                  </div>
                )}
                
                {error && (
                  <div className="p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-center space-x-3 text-rose-700 shadow-sm relative z-10">
                    <AlertCircle className="w-5 h-5 flex-shrink-0" />
                    <div>
                        <p className="font-bold">Generation failed</p>
                        <p className="font-medium text-sm mt-1">{error}</p>
                    </div>
                  </div>
                )}

                {jobStatus && mode === 'text' && (
                  <div className="w-full relative z-10 flex flex-col h-full">
                    <div className="flex justify-between items-center mb-6 border-b border-slate-100 pb-4">
                      <h3 className="text-2xl font-bold text-slate-900">Live Pipeline</h3>
                      <div className="text-sm font-mono bg-slate-100 px-3 py-1.5 rounded-lg text-slate-600 font-bold">
                        {elapsedTime.toFixed(1)}s
                      </div>
                    </div>
                    
                    <div className="flex-1 space-y-4 max-h-[400px] overflow-y-auto pr-4">
                      {visualStages.map((stage, idx) => {
                        const status = getStageStatus(stage.key)
                        return (
                          <div key={`${jobId || 'idle'}-${stage.key}`} className="flex items-start transition-opacity duration-300" style={{ opacity: status === 'pending' ? 0.4 : 1 }}>
                            <div className="flex flex-col items-center mr-4">
                              <div className={`w-8 h-8 rounded-full flex items-center justify-center border-2 ${
                                status === 'completed' ? 'bg-emerald-50 border-emerald-500 text-emerald-600' :
                                status === 'running' ? 'bg-indigo-50 border-indigo-500 text-indigo-600' :
                                status === 'failed' ? 'bg-rose-50 border-rose-500 text-rose-600' :
                                'bg-slate-50 border-slate-200 text-slate-300'
                              }`}>
                                {status === 'completed' && <CheckCircle2 className="w-5 h-5" />}
                                {status === 'running' && <Loader2 className="w-5 h-5 animate-spin" />}
                                {status === 'failed' && <AlertCircle className="w-5 h-5" />}
                                {status === 'pending' && <span className="w-2 h-2 rounded-full bg-slate-300"></span>}
                              </div>
                              {idx < visualStages.length - 1 && (
                                <div className={`w-0.5 h-8 my-1 ${
                                  status === 'completed' ? 'bg-emerald-200' : 'bg-slate-100'
                                }`}></div>
                              )}
                            </div>
                            <div className="pt-1">
                              <p className={`font-bold ${
                                status === 'completed' ? 'text-slate-900' :
                                status === 'running' ? 'text-indigo-700' :
                                status === 'failed' ? 'text-rose-700' :
                                'text-slate-400'
                              }`}>
                                {stage.label}
                              </p>
                              {status === 'running' && jobStatus.message && (
                                <p className="text-sm text-slate-500 mt-1 italic font-medium">{jobStatus.message}</p>
                              )}
                              {status === 'failed' && (jobStatus.error_message || jobStatus.error) && (
                                <div className="mt-2 p-2 bg-rose-50 border border-rose-100 rounded text-sm text-rose-700">
                                  <span className="font-bold">Error:</span> {jobStatus.error_message || jobStatus.error}
                                </div>
                              )}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                )}
                
                {jobStatus && mode === 'data' && (
                  <div className="space-y-10 w-full max-w-md mx-auto relative z-10 m-auto">
                    <div className="text-center">
                      <div className={`w-24 h-24 rounded-3xl flex items-center justify-center mx-auto mb-6 ${
                        jobStatus.status === 'running' ? 'bg-indigo-50 text-indigo-500' :
                        jobStatus.status === 'completed' ? 'bg-emerald-50 text-emerald-500' :
                        'bg-rose-50 text-rose-500'
                      }`}>
                        {jobStatus.status === 'running' && <Loader2 className="w-10 h-10 animate-spin" />}
                        {jobStatus.status === 'completed' && <CheckCircle2 className="w-10 h-10" />}
                        {jobStatus.status === 'failed' && <AlertCircle className="w-10 h-10" />}
                      </div>
                      
                      <h3 className="text-2xl font-bold text-slate-900 capitalize tracking-tight">
                        {jobStatus.status}
                      </h3>
                      
                      <p className="text-slate-500 mt-1 font-medium">{jobStatus.message || 'Processing...'}</p>
                    </div>
                    
                    <div className="bg-slate-50 p-6 rounded-2xl border border-slate-100">
                      <div className="flex justify-between text-sm mb-3">
                        <span className="text-slate-500 font-medium tracking-wide uppercase text-xs">Progress</span>
                        <span className="text-slate-900 font-bold">{safeNumber(jobStatus.progress)}%</span>
                      </div>
                      <div className="w-full bg-slate-200 rounded-full h-2 overflow-hidden">
                        <div 
                          className={`h-full rounded-full transition-all duration-500 ${
                            jobStatus.status === 'failed' ? 'bg-rose-500' : 
                            jobStatus.status === 'completed' ? 'bg-emerald-500' : 'bg-indigo-500'
                          }`}
                          style={{ width: `${Math.min(100, Math.max(0, safeNumber(jobStatus.progress)))}%` }}
                        ></div>
                      </div>
                    </div>
                    
                    {isCompleted && (
                      <button 
                        onClick={() => router.push('/validation')}
                        className="w-full py-4 bg-slate-900 hover:bg-slate-800 text-white rounded-xl font-medium transition-all shadow-md shadow-slate-900/10"
                      >
                        Continue to Validation →
                      </button>
                    )}
                  </div>
                )}
                
              </div>
            </div>
          </div>
        </>
      )}

      {showTextResult && (
        <div className="space-y-8 animate-in fade-in duration-700">
          <div className="text-center pt-8 pb-4">
            <div className={`w-20 h-20 rounded-full flex items-center justify-center mx-auto mb-6 shadow-sm border bg-emerald-50 border-emerald-100`}>
              <CheckCircle2 className="w-10 h-10 text-emerald-500" />
            </div>
            <h2 className="text-4xl font-bold tracking-tight text-slate-900">
              Synthetic Dataset Ready
            </h2>
            <div className="mt-3 flex items-center justify-center space-x-3">
              <span className="font-mono bg-slate-100 text-slate-600 px-4 py-1.5 rounded-full text-sm font-bold">
                {finalData?.dataset?.filename || 'geneda_synthetic_dataset.csv'}
              </span>
              <span className="text-sm font-bold text-slate-400 uppercase tracking-wider">
                {elapsedTime.toFixed(1)}s Generation Time
              </span>
            </div>
          </div>
          
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
            <div className="col-span-1 space-y-8">
              <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm">
                <h3 className="text-lg font-bold mb-6 flex items-center space-x-3 text-slate-900">
                  <Activity className="w-6 h-6 text-indigo-600" />
                  <span>Final Metrics</span>
                </h3>

                <div className="space-y-4 text-sm">
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Rows Generated</span>
                    <span className="text-slate-900 font-bold">{finalData?.rows?.toLocaleString() || textRows} rows</span>
                  </div>
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Columns</span>
                    <span className="text-slate-900 font-bold">{finalData?.columns?.length || '-'} columns</span>
                  </div>
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Structural Validity</span>
                    <span className="text-emerald-600 font-bold">
                      {finalData?.metrics?.structural_validity !== undefined 
                        ? `${(finalData.metrics.structural_validity * 100).toFixed(1)}%` 
                        : 'Not Evaluated'}
                    </span>
                  </div>
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Constraint Fidelity</span>
                    <span className="text-indigo-600 font-bold">
                      {finalData?.metrics?.constraint_fidelity !== undefined 
                        ? `${(finalData.metrics.constraint_fidelity * 100).toFixed(1)}%` 
                        : 'Not Evaluated'}
                    </span>
                  </div>
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Distribution Fidelity</span>
                    <span className="text-indigo-600 font-bold">
                       {finalData?.metrics?.distribution_fidelity !== undefined 
                        ? `${(finalData.metrics.distribution_fidelity * 100).toFixed(1)}%` 
                        : 'Not Evaluated'}
                    </span>
                  </div>
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Relationship Fidelity</span>
                    <span className="text-indigo-600 font-bold">
                       {finalData?.metrics?.relationship_fidelity !== undefined 
                        ? `${(finalData.metrics.relationship_fidelity * 100).toFixed(1)}%` 
                        : 'Not Evaluated'}
                    </span>
                  </div>
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Privacy Gate</span>
                    <span className="text-emerald-600 font-bold">
                      {finalData?.metrics?.privacy_gate ? (finalData.metrics.privacy_gate.toLowerCase() === 'low' ? 'PASS' : 'FAIL') : 'Not Evaluated'}
                    </span>
                  </div>
                  <div className="flex justify-between items-center pb-3 border-b border-slate-100">
                    <span className="text-slate-500 font-medium">Overall Quality</span>
                    <span className="text-indigo-600 font-bold text-lg">
                      {finalData?.metrics?.overall_quality !== undefined 
                        ? `${(finalData.metrics.overall_quality * 100).toFixed(1)}%` 
                        : 'Not Evaluated'}
                    </span>
                  </div>
                  <div className="flex justify-between items-center pt-2">
                    <span className="text-slate-600 font-bold uppercase tracking-wider text-xs">Release Eligibility</span>
                    <span className={`px-4 py-1.5 rounded-full text-xs font-bold ${
                      finalData?.release?.eligible
                        ? "bg-emerald-50 text-emerald-600 border border-emerald-200"
                        : "bg-rose-50 text-rose-600 border border-rose-200"
                      }`}>
                      {finalData?.release?.eligible ? 'PASS' : 'FAIL'}
                    </span>
                  </div>
                </div>
              </div>

              <div className="space-y-4">
                <button
                  onClick={() => window.open(`${API_URL.replace('/api', '')}/api/projects/${projectId}/download?job_id=${jobId}`, '_blank')}
                  className="w-full py-4 bg-slate-900 hover:bg-slate-800 text-white rounded-xl font-medium transition-all shadow-md shadow-slate-900/10 flex items-center justify-center space-x-2"
                >
                  <Download className="w-5 h-5" />
                  <span>Download CSV</span>
                </button>
                <button
                  onClick={() => router.push('/validation')}
                  className="w-full py-4 bg-white border border-slate-200 hover:bg-slate-50 text-slate-700 rounded-xl font-medium transition-all shadow-sm flex items-center justify-center space-x-2"
                >
                  <ShieldCheck className="w-5 h-5" />
                  <span>View Validation</span>
                </button>
              </div>
            </div>

            <div className="col-span-1 lg:col-span-2 space-y-8">
              {finalData?.candidate_results && finalData.candidate_results.length > 0 && (
                <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm">
                  <h3 className="text-lg font-bold text-slate-900 mb-6 flex items-center space-x-2">
                    <Database className="w-6 h-6 text-indigo-500" />
                    <span>Candidate Models Evaluated</span>
                  </h3>
                  <div className="space-y-4">
                    {finalData.candidate_results.map((c: any, idx: number) => {
                      const isSkipped = c.status === 'skipped';
                      const isFailed = c.status === 'failed';
                      const genName = c.generator || c.generator_name || 'Candidate';
                      const genTime = c.generation_time_seconds ?? c.generation_time_sec;
                      return (
                        <div key={idx} className={`p-4 rounded-xl border flex justify-between items-center ${isSkipped ? 'bg-slate-50 border-slate-100 opacity-70' : isFailed ? 'bg-rose-50 border-rose-200' : 'bg-white border-slate-200 shadow-sm'}`}>
                          <div>
                            <div className="flex items-center space-x-2">
                              <span className="font-bold text-slate-900">{genName}</span>
                              {isSkipped && <span className="text-[10px] font-bold text-slate-500 bg-slate-200 px-2 py-0.5 rounded uppercase">Early Stopping</span>}
                              {isFailed && <span className="text-[10px] font-bold text-rose-700 bg-rose-200 px-2 py-0.5 rounded uppercase">Failed</span>}
                              {!isSkipped && !isFailed && <span className="text-[10px] font-bold text-emerald-700 bg-emerald-100 px-2 py-0.5 rounded uppercase">Success</span>}
                            </div>
                            {!isSkipped && !isFailed && genTime !== undefined && (
                              <p className="text-xs text-slate-500 mt-1">Generation Time: {Number(genTime).toFixed(1)}s</p>
                            )}
                            {isFailed && (
                              <p className="text-xs text-rose-600 mt-1 font-mono font-medium">{c.error_code || c.error_message || "Generation Error"}</p>
                            )}
                          </div>
                          {!isSkipped && !isFailed && c.fidelity_metrics?.overall_score !== undefined && (
                            <div className="text-right">
                              <span className="text-xs text-slate-500 font-semibold block mb-1">Fidelity Score</span>
                              <span className="font-bold text-indigo-600">
                                {(c.fidelity_metrics.overall_score * 100).toFixed(1)}%
                              </span>
                            </div>
                          )}
                        </div>
                      )
                    })}
                  </div>
                  {finalData.candidate_results.some((c: any) => c.status === 'completed' || c.status === 'success') && (
                    <div className="mt-6 p-4 bg-indigo-50 border border-indigo-100 rounded-xl">
                      <p className="text-sm text-indigo-900 font-medium">
                        <span className="font-bold block mb-1 uppercase tracking-wider text-xs">Selected Generator:</span>
                        {finalData.selected_generator || finalData.generator || "Statistical_DomainPrior"}
                      </p>
                      <p className="text-sm text-indigo-900 font-medium mt-2">
                        <span className="font-bold block mb-1 uppercase tracking-wider text-xs">Generation Mode:</span>
                        {finalData.generation_mode || "SPECIFICATION_DRIVEN"}
                      </p>
                      <p className="text-xs text-indigo-700 mt-2">Highest validated fidelity under current release policy.</p>
                    </div>
                  )}
                </div>
              )}

              {history.length > 1 && (
                <div className="bg-amber-50 border border-amber-200 rounded-3xl p-8 shadow-sm">
                  <h3 className="text-lg font-bold text-amber-900 mb-4 flex items-center space-x-2">
                    <GitBranch className="w-6 h-6 text-amber-600" />
                    <span>Adaptive Refinement Applied</span>
                  </h3>
                  
                  <p className="text-amber-800 mb-6 text-sm">
                    The initial generation did not meet release criteria. The system automatically entered a self-refinement loop to repair weak regions.
                  </p>
                  
                  <div className="space-y-3">
                    {history.map((h, idx) => (
                      <div key={idx} className={`p-4 rounded-xl border flex justify-between items-center ${
                        idx === history.length - 1 ? 'bg-white border-amber-300 shadow-sm' : 'bg-amber-100/50 border-amber-200/50'
                      }`}>
                        <div>
                          <span className="font-bold text-slate-900 mr-2">Iteration {h.version}</span>
                          {idx === history.length - 1 && (
                            <span className="text-[10px] font-bold text-emerald-700 bg-emerald-100 px-2 py-0.5 rounded uppercase">Criteria Satisfied</span>
                          )}
                          <p className="text-xs text-slate-600 mt-1">
                            {h.weak_region !== 'None' ? `Targeted repair: ${h.weak_region}` : 'Validation passed'}
                          </p>
                        </div>
                        <div className="text-right">
                          <span className="text-xs text-slate-500 font-semibold block mb-1">Overall Quality</span>
                          <span className={`font-bold ${idx === history.length - 1 ? 'text-emerald-600' : 'text-slate-700'}`}>
                            {((h.quality?.overall_score || 0) * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            
              <div className="bg-white border border-slate-200 rounded-3xl overflow-hidden flex flex-col shadow-sm max-h-[500px]">
                <div className="p-6 border-b border-slate-200 bg-slate-50/50">
                  <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wider flex items-center space-x-2">
                    <Database className="w-4 h-4 text-slate-500" />
                    <span>Preview Dataset (First 10 Rows)</span>
                  </h3>
                </div>
                <div className="overflow-auto p-0">
                  {preview && preview.preview && preview.columns ? (
                    <table key={`${jobId || 'idle'}-preview-table`} className="w-full text-sm text-left whitespace-nowrap">
                      <thead className="text-xs text-slate-500 uppercase tracking-wider border-b border-slate-200 bg-slate-50/30 sticky top-0">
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
                      Loading preview...
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default function GenerationPage() {
  return (
    <Suspense fallback={<div className="p-12 text-center text-slate-500">Loading...</div>}>
      <GenerationContent />
    </Suspense>
  )
}
