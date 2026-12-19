'use client'

import React, { useState, useEffect, useRef, Suspense } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { 
  Database, 
  FileText, 
  ShieldCheck, 
  Upload as UploadIcon, 
  File as FileIcon, 
  Play, 
  Loader2, 
  CheckCircle2, 
  AlertCircle,
  ArrowRight,
  Sparkles,
  Download
} from 'lucide-react'
import { apiClient, API_URL } from '@/lib/api'

type ProjectId = string
type JobId = string

function safeNumber(val: any, fallback = 0): number {
  const parsed = Number(val)
  return isNaN(parsed) ? fallback : parsed
}

interface PipelineStage {
  key: string
  label: string
}

const pipelineStages: PipelineStage[] = [
  { key: 'model_initialization', label: 'Model Initialization' },
  { key: 'dataset_planning', label: 'Dataset Planning' },
  { key: 'finalizing_strategy', label: 'Finalizing Strategy' },
  { key: 'synthetic_generation', label: 'Synthetic Generation' },
  { key: 'release', label: 'Dataset Ready' },
]

function GenerationContent() {
  const router = useRouter()
  const searchParams = useSearchParams()
  
  const [projectId, setProjectId] = useState<string | null>(null)
  const [mode, setMode] = useState<'data' | 'text' | 'text_ref'>('data')
  
  // Data -> Synthetic parameters
  const [objective, setObjective] = useState('General Synthesis')
  const [dataRows, setDataRows] = useState(1000)
  const [dataFile, setDataFile] = useState<File | null>(null)
  const [dataFileName, setDataFileName] = useState<string>('')
  const [isDragging, setIsDragging] = useState(false)
  const [readyProjects, setReadyProjects] = useState<any[]>([])

  // Text -> Synthetic parameters
  const [textPrompt, setTextPrompt] = useState('')
  const [textRows, setTextRows] = useState(1000)
  const [referenceFile, setReferenceFile] = useState<File | null>(null)
  const [referenceDatasetId, setReferenceDatasetId] = useState<string | null>(null)
  const [isUploadingRef, setIsUploadingRef] = useState(false)
  const [uploadRefSuccess, setUploadRefSuccess] = useState(false)
  
  // Execution status
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [jobId, setJobId] = useState<string | null>(null)
  const [jobStatus, setJobStatus] = useState<any>(null)
  const [datasetPreview, setDatasetPreview] = useState<{ columns: string[]; rows: number; preview: any[] } | null>(null)
  const [previewLoading, setPreviewLoading] = useState(false)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [elapsedTime, setElapsedTime] = useState(0)
  const [health, setHealth] = useState<any>(null)
  
  const pollingRef = useRef<NodeJS.Timeout | null>(null)
  const timerRef = useRef<NodeJS.Timeout | null>(null)
  const isSubmitting = useRef(false)
  const jobStartTimeRef = useRef<number>(0)

  const resetGenerationState = () => {
    if (pollingRef.current) clearInterval(pollingRef.current)
    if (timerRef.current) clearInterval(timerRef.current)
    
    setJobId(null)
    setJobStatus(null)
    setDatasetPreview(null)
    setPreviewLoading(false)
    setPreviewError(null)
    setError(null)
    setElapsedTime(0)
    setLoading(false)
    isSubmitting.current = false
  }

  const switchMode = (newMode: 'data' | 'text' | 'text_ref') => {
    resetGenerationState()
    setMode(newMode)
    setError(null)
  }

  useEffect(() => {
    // Check text LLM readiness in background
    apiClient.get('/text-to-synthetic/ready')
      .then(res => setHealth(res.data))
      .catch(() => setHealth({ status: 'ready' }))

    // Fetch existing stream-ready projects for quick picker
    fetch('http://127.0.0.1:5000/api/projects/')
      .then(r => r.json())
      .then(data => {
        if (data.success && Array.isArray(data.data)) {
          setReadyProjects(data.data.filter((p: any) => p.dataset_path || p.dataset_hash || p.state === 'COMPLETED'))
        }
      })
      .catch(() => {})

    // Check query mode parameter
    const queryMode = searchParams.get('mode')
    if (queryMode === 'text') {
      setMode('text')
    } else if (queryMode === 'text_ref') {
      setMode('text_ref')
    } else {
      setMode('data')
    }

    // Only restore job if one is ACTIVELY running right now
    const existingId = localStorage.getItem('geneda_project_id')
    if (existingId) {
      apiClient.get(`/projects/${existingId}`)
        .then(res => {
          const state = res.data?.data?.state
          const latestJobId = res.data?.data?.latest_job_id
          if (state === 'GENERATING' && latestJobId) {
            setProjectId(existingId)
            setJobId(latestJobId)
            setLoading(true)
            startPolling(existingId, latestJobId)
          }
        })
        .catch(() => {
          localStorage.removeItem('geneda_project_id')
        })
    }

    return () => {
      if (pollingRef.current) clearInterval(pollingRef.current)
      if (timerRef.current) clearInterval(timerRef.current)
    }
  }, [router, searchParams])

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
    setIsUploadingRef(true)
    setError(null)
    setUploadRefSuccess(false)
    const formData = new FormData()
    formData.append('file', file)
    try {
      const response = await apiClient.post('/datasets/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      const refId = response.data?.data?.project_id
      setReferenceDatasetId(refId)
      setUploadRefSuccess(true)
    } catch (err: any) {
      setError(err.message || 'Failed to upload reference dataset')
    } finally {
      setIsUploadingRef(false)
    }
  }

  const handleGenerate = async () => {
    if (isSubmitting.current) return
    isSubmitting.current = true
    
    setError(null)
    setLoading(true)

    try {
      if (mode === 'data') {
        let activeProjectId = projectId

        // If user provided a new file, upload it
        if (dataFile) {
          const formData = new FormData()
          formData.append('file', dataFile)
          const uploadRes = await apiClient.post('/datasets/upload', formData, {
            headers: { 'Content-Type': 'multipart/form-data' }
          })
          const uploadedId = uploadRes.data?.data?.project_id
          if (uploadedId) {
            activeProjectId = uploadedId
            localStorage.setItem('geneda_project_id', uploadedId)
            setProjectId(uploadedId)
          }
        }

        if (!activeProjectId) {
          throw new Error("Please select or upload a dataset file.")
        }

        const response = await apiClient.post(`/projects/${activeProjectId}/generate`, {
          objective,
          rows: dataRows
        })
        const newJobId = response.data?.data?.job_id
        if (!newJobId) throw new Error("No Job ID returned from synthesis.")
        
        setJobId(newJobId)
        setJobStatus({ status: 'running', progress: 5, message: 'Dataset synthesis initiated...' })
        startTimer()
        startPolling(activeProjectId, newJobId)
      } else {
        // Text Only or Text + Reference
        if (!textPrompt.trim()) {
          throw new Error("Please describe your dataset requirements.")
        }

        const payload: any = {
          prompt: textPrompt,
          rows: textRows,
          mode: mode === 'text_ref' ? 'TEXT_PLUS_REFERENCE' : 'TEXT_ONLY'
        }
        if (mode === 'text_ref' && referenceDatasetId) {
          payload.reference_project_id = referenceDatasetId
        }

        const response = await apiClient.post('/text-to-synthetic/start', payload)
        const newJobId = response.data?.data?.job_id
        const newProjectId = response.data?.data?.project_id

        if (!newJobId) throw new Error("Failed to start text-to-synthetic pipeline.")

        if (newProjectId) {
          setProjectId(newProjectId)
          localStorage.setItem('geneda_project_id', newProjectId)
        }

        setJobId(newJobId)
        setJobStatus({ 
          status: 'running', 
          progress: 10, 
          stage: 'model_initialization',
          message: 'Initializing generative model...' 
        })
        startTimer()
        startPolling(newProjectId || 'text_to_synthetic', newJobId)
      }
    } catch (err: any) {
      setError(err?.response?.data?.error || err.message || 'Generation failed to start')
      setLoading(false)
      isSubmitting.current = false
      stopTimer()
    }
  }

  const startPolling = (pId: ProjectId, jId: JobId) => {
    if (pollingRef.current) clearInterval(pollingRef.current)
    startTimer()

    pollingRef.current = setInterval(async () => {
      await pollJob(pId, jId)
    }, 1500)

    pollJob(pId, jId)
  }

  const fetchDatasetPreview = async (pId: ProjectId) => {
    setPreviewLoading(true)
    setPreviewError(null)
    try {
      const res = await apiClient.get(`/projects/${pId}/final/preview`)
      if (res.data?.columns && Array.isArray(res.data?.preview)) {
        setDatasetPreview({
          columns: res.data.columns,
          rows: res.data.rows ?? res.data.preview.length,
          preview: res.data.preview
        })
      }
    } catch (err: any) {
      setPreviewError(err?.message || 'Preview could not be loaded.')
    } finally {
      setPreviewLoading(false)
    }
  }

  const handleDownloadDataset = () => {
    const activeId = projectId || localStorage.getItem('geneda_project_id')
    const activeJobId = jobId || localStorage.getItem('geneda_job_id')
    if (!activeId) return
    const query = activeJobId ? `?job_id=${encodeURIComponent(activeJobId)}` : ''
    window.open(`${API_URL}/projects/${activeId}/download${query}`, '_blank')
  }

  const handleValidateDataset = () => {
    const activeId = projectId || localStorage.getItem('geneda_project_id')
    const activeJobId = jobId || localStorage.getItem('geneda_job_id')
    if (!activeId) return
    const params = new URLSearchParams({ project_id: activeId })
    if (activeJobId) params.set('job_id', activeJobId)
    router.push(`/validation?${params.toString()}`)
  }

  const pollJob = async (pId: ProjectId, jId: JobId) => {
    try {
      let response: any
      if (mode === 'data') {
        response = await apiClient.get(`/projects/${pId}/jobs/${jId}`)
      } else {
        response = await apiClient.get(`/jobs/${jId}`).catch(() => 
          apiClient.get(`/projects/${pId}/jobs/${jId}`)
        )
      }

      const job = response.data?.data
      if (!job) return

      const safeProgress = typeof job.progress === 'number' 
        ? job.progress 
        : (job.status === 'completed' ? 100 : 15)

      setJobStatus({
        status: job.status,
        progress: safeProgress,
        stage: job.stage || 'synthetic_generation',
        message: job.message || `${job.status}...`
      })

      if (job.status === 'completed' || job.status === 'failed') {
        if (pollingRef.current) clearInterval(pollingRef.current)
        stopTimer()
        setLoading(false)
        isSubmitting.current = false
        
        if (job.status === 'failed') {
          setError(job.error || job.message || 'Generation failed.')
        } else if (job.status === 'completed') {
          setProjectId(pId)
          setJobId(jId)
          localStorage.setItem('geneda_project_id', pId)
          localStorage.setItem('geneda_job_id', jId)
          fetchDatasetPreview(pId)
        }
      }
    } catch (err: any) {
      if (err?.code === 'JOB_NOT_FOUND' || err?.code === 'PROJECT_NOT_FOUND') {
        if (pollingRef.current) clearInterval(pollingRef.current)
        stopTimer()
        setError("Job not found.")
        setLoading(false)
        isSubmitting.current = false
      }
    }
  }

  const isCompleted = jobStatus?.status === 'completed'

  const getStageStatus = (stageKey: string) => {
    if (!jobStatus) return 'pending'
    if (jobStatus.status === 'completed') return 'completed'
    
    const normalizedStage = jobStatus.stage === 'quality_privacy_validation'
      ? 'synthetic_generation'
      : jobStatus.stage
    const stageIndex = pipelineStages.findIndex(s => s.key === stageKey)
    const currentStageIndex = pipelineStages.findIndex(s => s.key === normalizedStage)
    
    if (jobStatus.status === 'failed') {
      if (stageIndex < currentStageIndex) return 'completed'
      if (stageIndex === currentStageIndex) return 'failed'
      return 'pending'
    }
    
    if (currentStageIndex === -1) return 'pending'
    if (stageIndex < currentStageIndex) return 'completed'
    if (stageIndex === currentStageIndex) return 'running'
    return 'pending'
  }

  return (
    <div className="max-w-5xl mx-auto space-y-8 animate-in fade-in duration-500 pb-20">
      {/* Top Header & Modality Selectors */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold tracking-tight text-slate-900">Synthetic Generation</h2>
          <p className="text-slate-500 mt-2 max-w-2xl">
            {mode === 'data' 
              ? 'Configure and generate your privacy-safe synthetic dataset from uploaded or existing data.'
              : mode === 'text'
              ? 'Describe the dataset you need in natural language to generate from scratch.'
              : 'Describe the dataset in natural language with an optional reference dataset for high-fidelity realism.'}
          </p>
        </div>
        
        {/* Modality Tabs */}
        <div className="flex bg-slate-100 p-1.5 rounded-2xl self-start sm:self-auto shadow-inner">
          <button 
            onClick={() => switchMode('data')}
            className={`px-4 py-2.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-2 cursor-pointer ${
              mode === 'data' 
                ? 'bg-white text-indigo-700 shadow-sm' 
                : 'text-slate-500 hover:text-slate-800'
            }`}
          >
            <Database className="w-4 h-4 text-indigo-600" />
            <span>Data → Synthetic</span>
          </button>

          <button 
            onClick={() => switchMode('text')}
            className={`px-4 py-2.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-2 cursor-pointer ${
              mode === 'text' 
                ? 'bg-white text-indigo-700 shadow-sm' 
                : 'text-slate-500 hover:text-slate-800'
            }`}
          >
            <FileText className="w-4 h-4 text-indigo-600" />
            <span>Text Only</span>
          </button>

          <button 
            onClick={() => switchMode('text_ref')}
            className={`px-4 py-2.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-2 cursor-pointer ${
              mode === 'text_ref' 
                ? 'bg-white text-indigo-700 shadow-sm' 
                : 'text-slate-500 hover:text-slate-800'
            }`}
          >
            <ShieldCheck className="w-4 h-4 text-indigo-600" />
            <span>Text + Reference</span>
          </button>
        </div>
      </div>

      {/* Global Error Banner */}
      {error && !jobStatus && (
        <div className="p-4 bg-rose-50 border border-rose-200 rounded-2xl flex items-center space-x-3 text-rose-700 shadow-sm animate-in fade-in">
          <AlertCircle className="w-5 h-5 flex-shrink-0" />
          <div>
            <p className="font-bold">Generation Notice</p>
            <p className="font-medium text-sm mt-0.5">{error}</p>
          </div>
        </div>
      )}

      {/* VIEW 1: DATA -> SYNTHETIC (Upload Dataset) */}
      {mode === 'data' && !jobStatus && (
        <div className="space-y-6 animate-in fade-in duration-300">
          <div>
            <h3 className="text-2xl font-bold tracking-tight text-slate-900">Upload Dataset</h3>
            <p className="text-slate-500 mt-1">Upload your raw dataset (CSV, XLSX, JSON) up to 100MB.</p>
          </div>

          <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm space-y-6">
            {/* Drag and Drop Zone */}
            <div 
              onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
              onDragLeave={(e) => { e.preventDefault(); setIsDragging(false); }}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                  setDataFile(e.dataTransfer.files[0]);
                  setDataFileName(e.dataTransfer.files[0].name);
                  setError(null);
                }
              }}
              className={`border-2 border-dashed rounded-2xl p-12 flex flex-col items-center justify-center text-center transition-colors ${
                isDragging ? 'border-indigo-500 bg-indigo-50/50' : 'border-slate-200 hover:bg-slate-50'
              }`}
            >
              <UploadIcon className="w-12 h-12 text-slate-400 mb-4" />
              <h3 className="text-lg font-medium text-slate-900">Drag and drop your file here</h3>
              <p className="text-slate-500 mt-1 mb-6">or click to browse from your computer</p>
              
              <input 
                type="file" 
                id="data-file-upload" 
                className="hidden" 
                accept=".csv,.xlsx,.xls,.json"
                onChange={(e) => {
                  if (e.target.files && e.target.files[0]) {
                    setDataFile(e.target.files[0]);
                    setDataFileName(e.target.files[0].name);
                    setError(null);
                  }
                }}
              />
              <label 
                htmlFor="data-file-upload" 
                className="px-6 py-3 bg-white border border-slate-200 hover:bg-slate-50 text-slate-700 rounded-xl font-medium cursor-pointer transition-colors shadow-sm"
              >
                Select File
              </label>
            </div>

            {/* Selected File & Generation Configuration */}
            {dataFile && (
              <div className="p-6 bg-slate-50 border border-slate-200 rounded-2xl space-y-5 animate-in fade-in duration-300">
                <div className="flex items-center justify-between pb-4 border-b border-slate-200">
                  <div className="flex items-center space-x-4">
                    <div className="w-12 h-12 bg-indigo-100 text-indigo-700 rounded-xl flex items-center justify-center">
                      <FileIcon className="w-6 h-6" />
                    </div>
                    <div>
                      <p className="font-semibold text-slate-900 text-base">{dataFile.name}</p>
                      <p className="text-xs text-slate-500 mt-0.5">{(dataFile.size / (1024 * 1024)).toFixed(2)} MB • Ready for synthesis</p>
                    </div>
                  </div>
                  <button 
                    type="button" 
                    onClick={() => { setDataFile(null); setDataFileName(''); }}
                    className="text-xs text-slate-500 hover:text-slate-800 font-medium px-3 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50"
                  >
                    Change File
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
                  <div>
                    <label className="block text-xs font-bold uppercase tracking-wider text-slate-600 mb-2">Generative Objective</label>
                    <select
                      value={objective}
                      onChange={(e) => setObjective(e.target.value)}
                      disabled={loading}
                      className="w-full bg-white border border-slate-200 rounded-xl px-4 py-3 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 shadow-sm"
                    >
                      <option>General Synthesis</option>
                      <option>Analytics Optimization</option>
                      <option>Class Balancing</option>
                      <option>Stress Testing</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-xs font-bold uppercase tracking-wider text-slate-600 mb-2">Target Rows</label>
                    <input
                      type="number"
                      value={dataRows}
                      onChange={(e) => setDataRows(safeNumber(e.target.value, 1000))}
                      disabled={loading}
                      className="w-full bg-white border border-slate-200 rounded-xl px-4 py-3 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 shadow-sm"
                    />
                  </div>
                </div>

                <button
                  onClick={handleGenerate}
                  disabled={loading}
                  className="w-full py-4 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl font-medium transition-all shadow-md shadow-indigo-600/20 flex items-center justify-center space-x-2 text-base cursor-pointer"
                >
                  {loading ? (
                    <><Loader2 className="w-5 h-5 animate-spin" /><span>Uploading & Generating...</span></>
                  ) : (
                    <><Play className="w-5 h-5 fill-current" /><span>Generate Dataset</span></>
                  )}
                </button>
              </div>
            )}

            {/* Quick-Pick From Existing Stream-Ready Datasets */}
            {readyProjects.length > 0 && !dataFile && (
              <div className="pt-4 border-t border-slate-100">
                <p className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">Or Pick From Existing Stream-Ready Datasets</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {readyProjects.slice(0, 4).map(p => {
                    const isSelected = projectId === p.project_id;
                    const label = p.original_prompt
                      ? p.original_prompt.substring(0, 45) + (p.original_prompt.length > 45 ? '…' : '')
                      : (p.dataset_name || p.filename || p.project_id);
                    return (
                      <button
                        key={p.project_id}
                        type="button"
                        onClick={() => {
                          setProjectId(p.project_id);
                          localStorage.setItem('geneda_project_id', p.project_id);
                          setDataFileName(label);
                        }}
                        className={`p-3 text-left border rounded-xl transition-all flex items-center space-x-3 cursor-pointer ${
                          isSelected
                            ? 'border-indigo-500 bg-indigo-50/60 ring-1 ring-indigo-500 text-indigo-900'
                            : 'border-slate-200 hover:border-slate-300 text-slate-700 bg-slate-50/50'
                        }`}
                      >
                        <Database className="w-4 h-4 text-indigo-500 flex-shrink-0" />
                        <div className="truncate text-xs">
                          <p className="font-semibold truncate">{label}</p>
                          <p className="text-slate-400 text-[10px]">{p.rows ?? p.row_count ?? '?'} rows</p>
                        </div>
                      </button>
                    );
                  })}
                </div>

                {projectId && !dataFile && (
                  <div className="mt-4 p-5 bg-slate-50 rounded-2xl border border-slate-200 space-y-4 animate-in fade-in duration-300">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold uppercase tracking-wider text-slate-600 mb-1.5">Objective</label>
                        <select
                          value={objective}
                          onChange={(e) => setObjective(e.target.value)}
                          className="w-full bg-white border border-slate-200 rounded-xl px-3 py-2 text-xs text-slate-900"
                        >
                          <option>General Synthesis</option>
                          <option>Analytics Optimization</option>
                          <option>Class Balancing</option>
                          <option>Stress Testing</option>
                        </select>
                      </div>
                      <div>
                        <label className="block text-xs font-bold uppercase tracking-wider text-slate-600 mb-1.5">Target Rows</label>
                        <input
                          type="number"
                          value={dataRows}
                          onChange={(e) => setDataRows(safeNumber(e.target.value, 1000))}
                          className="w-full bg-white border border-slate-200 rounded-xl px-3 py-2 text-xs text-slate-900"
                        />
                      </div>
                    </div>

                    <button
                      onClick={handleGenerate}
                      disabled={loading}
                      className="w-full py-3 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl font-medium text-sm transition-all shadow-md shadow-indigo-600/20 flex items-center justify-center space-x-2 cursor-pointer"
                    >
                      <Play className="w-4 h-4 fill-current" />
                      <span>Generate from Selected Dataset</span>
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* VIEW 2 & 3: TEXT ONLY / TEXT + REFERENCE */}
      {(mode === 'text' || mode === 'text_ref') && !jobStatus && (
        <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm space-y-6 animate-in fade-in duration-300">
          <div className="flex items-center justify-between pb-4 border-b border-slate-100">
            <div>
              <h3 className="text-xl font-bold text-slate-900">
                {mode === 'text' ? 'Text-to-Synthetic Prompt' : 'Text + Reference Guided Synthesis'}
              </h3>
              <p className="text-slate-500 text-sm mt-0.5">
                {mode === 'text'
                  ? 'Describe entities, fields, relationships, and distributions in plain English.'
                  : 'Combine natural language requirements with real sample structures.'}
              </p>
            </div>
            
            {health && (
              <div className="flex items-center space-x-2 bg-emerald-50 text-emerald-700 px-3 py-1.5 rounded-full text-xs font-bold">
                <span className="w-2 h-2 rounded-full bg-emerald-500"></span>
                <span>LLM READY</span>
              </div>
            )}
          </div>

          <div className="space-y-4">
            <div>
              <label className="block text-xs font-bold uppercase tracking-wider text-slate-600 mb-2">
                Dataset Prompt Specification
              </label>
              <textarea
                rows={5}
                value={textPrompt}
                onChange={(e) => setTextPrompt(e.target.value)}
                placeholder="e.g. Create a realistic banking transaction dataset representing customer accounts, daily transactions, card types, merchant categories, amounts, fraud flags, and geographical locations..."
                className="w-full bg-slate-50/70 border border-slate-200 rounded-2xl p-4 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 transition-all resize-none shadow-inner"
              />
            </div>

            {mode === 'text_ref' && (
              <div className="p-5 bg-indigo-50/50 border border-indigo-100 rounded-2xl space-y-3">
                <label className="block text-xs font-bold uppercase tracking-wider text-indigo-900">
                  Reference Dataset (CSV, XLSX, JSON)
                </label>
                <div className="flex items-center space-x-3">
                  <input
                    type="file"
                    id="ref-upload"
                    accept=".csv,.xlsx,.json"
                    className="hidden"
                    onChange={(e) => {
                      if (e.target.files && e.target.files[0]) {
                        setReferenceFile(e.target.files[0])
                        handleReferenceUpload(e.target.files[0])
                      }
                    }}
                  />
                  <label
                    htmlFor="ref-upload"
                    className="px-4 py-2 bg-white border border-indigo-200 text-indigo-700 hover:bg-indigo-50 rounded-xl text-xs font-bold cursor-pointer transition-all shadow-sm flex items-center space-x-2"
                  >
                    <UploadIcon className="w-3.5 h-3.5" />
                    <span>{referenceFile ? 'Change Reference File' : 'Select Reference File'}</span>
                  </label>
                  {isUploadingRef && <Loader2 className="w-4 h-4 animate-spin text-indigo-600" />}
                  {uploadRefSuccess && (
                    <span className="text-xs font-bold text-emerald-600 flex items-center space-x-1">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      <span>{referenceFile?.name} attached</span>
                    </span>
                  )}
                </div>
              </div>
            )}

            <div>
              <label className="block text-xs font-bold uppercase tracking-wider text-slate-600 mb-2">
                Target Rows
              </label>
              <input
                type="number"
                value={textRows}
                onChange={(e) => setTextRows(safeNumber(e.target.value, 1000))}
                className="w-full sm:w-64 bg-white border border-slate-200 rounded-xl px-4 py-3 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 shadow-sm"
              />
            </div>

            <button
              onClick={handleGenerate}
              disabled={loading || !textPrompt.trim()}
              className="w-full py-4 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-xl font-medium transition-all shadow-md shadow-indigo-600/20 flex items-center justify-center space-x-2 text-base cursor-pointer"
            >
              {loading ? (
                <><Loader2 className="w-5 h-5 animate-spin" /><span>Generating Synthetic Dataset...</span></>
              ) : (
                <><Play className="w-5 h-5 fill-current" /><span>Generate Dataset</span></>
              )}
            </button>
          </div>
        </div>
      )}

      {/* VIEW 4: LIVE PIPELINE & PROGRESS (Active or Completed) */}
      {jobStatus && (
        <div className={`bg-white border border-slate-200 rounded-3xl p-10 mx-auto shadow-sm animate-in fade-in duration-300 ${isCompleted ? 'max-w-5xl' : 'max-w-3xl'}`}>
          <div className="space-y-8">
            <div className="text-center">
              <div className={`w-20 h-20 rounded-3xl flex items-center justify-center mx-auto mb-4 shadow-sm ${
                jobStatus.status === 'running' ? 'bg-indigo-50 text-indigo-600' :
                jobStatus.status === 'completed' ? 'bg-emerald-50 text-emerald-600' :
                'bg-rose-50 text-rose-600'
              }`}>
                {jobStatus.status === 'running' && <Loader2 className="w-10 h-10 animate-spin" />}
                {jobStatus.status === 'completed' && <CheckCircle2 className="w-10 h-10" />}
                {jobStatus.status === 'failed' && <AlertCircle className="w-10 h-10" />}
              </div>

              <h3 className="text-3xl font-bold text-slate-900 capitalize tracking-tight">
                {jobStatus.status === 'completed' ? 'Synthetic Dataset Ready' : jobStatus.status}
              </h3>
              <p className="text-slate-500 mt-2 font-medium">
                {jobStatus.message || (isCompleted ? 'Generation completed successfully.' : 'Processing dataset synthesis...')}
              </p>
              {elapsedTime > 0 && (
                <p className="text-xs font-mono font-bold text-slate-400 mt-1 uppercase tracking-wider">
                  {elapsedTime.toFixed(1)}s Elapsed
                </p>
              )}
            </div>

            {/* Progress Bar */}
            <div className="bg-slate-50 p-6 rounded-2xl border border-slate-100">
              <div className="flex justify-between text-sm mb-3">
                <span className="text-slate-500 font-bold tracking-wide uppercase text-xs">Progress</span>
                <span className="text-slate-900 font-bold">{safeNumber(jobStatus.progress)}%</span>
              </div>
              <div className="w-full bg-slate-200 rounded-full h-2.5 overflow-hidden">
                <div 
                  className={`h-full rounded-full transition-all duration-500 ${
                    jobStatus.status === 'failed' ? 'bg-rose-500' : 
                    jobStatus.status === 'completed' ? 'bg-emerald-500' : 'bg-indigo-500'
                  }`}
                  style={{ width: `${Math.min(100, Math.max(0, safeNumber(jobStatus.progress)))}%` }}
                ></div>
              </div>
            </div>

            {/* Live Pipeline Multi-Stage Tracker (For Text Generations) */}
            {mode !== 'data' && (
              <div className="space-y-3 pt-2 border-t border-slate-100">
                <p className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">Pipeline Milestones</p>
                <div className="space-y-2">
                  {pipelineStages.map((stage) => {
                    const status = getStageStatus(stage.key)
                    return (
                      <div key={stage.key} className="flex items-center space-x-3 text-sm">
                        <div className={`w-6 h-6 rounded-full flex items-center justify-center text-xs font-bold ${
                          status === 'completed' ? 'bg-emerald-100 text-emerald-700' :
                          status === 'running' ? 'bg-indigo-100 text-indigo-700 animate-pulse' :
                          status === 'failed' ? 'bg-rose-100 text-rose-700' :
                          'bg-slate-100 text-slate-400'
                        }`}>
                          {status === 'completed' ? '✓' : status === 'failed' ? '✕' : '•'}
                        </div>
                        <span className={`font-medium ${
                          status === 'completed' ? 'text-slate-900' :
                          status === 'running' ? 'text-indigo-600 font-bold' :
                          status === 'failed' ? 'text-rose-600' :
                          'text-slate-400'
                        }`}>
                          {stage.label}
                        </span>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}

            {/* Generated Dataset Preview */}
            {isCompleted && (
              <div className="space-y-4 pt-4 border-t border-slate-100">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h4 className="text-sm font-bold text-slate-900 uppercase tracking-wider">Generated Dataset Preview</h4>
                    <p className="text-xs text-slate-500 mt-0.5">
                      {datasetPreview
                        ? `${datasetPreview.rows} rows • ${datasetPreview.columns.length} columns (showing first ${datasetPreview.preview.length} rows)`
                        : 'Loading generated dataset...'}
                    </p>
                  </div>
                  <button
                    onClick={handleDownloadDataset}
                    className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl text-xs font-bold transition-all shadow-sm flex items-center space-x-2 cursor-pointer"
                  >
                    <Download className="w-4 h-4" />
                    <span>Download CSV</span>
                  </button>
                </div>

                {previewLoading ? (
                  <div className="flex items-center justify-center p-10 bg-slate-50 rounded-2xl border border-slate-100">
                    <Loader2 className="w-5 h-5 animate-spin text-indigo-600 mr-2" />
                    <span className="text-sm text-slate-500 font-medium">Loading dataset preview...</span>
                  </div>
                ) : previewError ? (
                  <div className="p-4 bg-amber-50 border border-amber-200 rounded-xl text-amber-800 text-sm">
                    {previewError} You can still download the dataset using the button above.
                  </div>
                ) : datasetPreview && datasetPreview.columns.length > 0 ? (
                  <div className="border border-slate-200 rounded-2xl overflow-hidden">
                    <div className="overflow-x-auto max-h-[380px]">
                      <table className="w-full text-sm text-left whitespace-nowrap">
                        <thead className="text-xs text-slate-500 uppercase tracking-wider border-b border-slate-200 bg-slate-50 sticky top-0">
                          <tr>
                            {datasetPreview.columns.map((col) => (
                              <th key={col} className="px-4 py-3 font-semibold">{col}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 bg-white">
                          {datasetPreview.preview.map((row, i) => (
                            <tr key={i} className="hover:bg-slate-50/80 transition-colors">
                              {datasetPreview.columns.map((col) => (
                                <td key={col} className="px-4 py-3 text-slate-700 font-medium">
                                  {String(row[col] ?? '')}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : null}
              </div>
            )}

            {/* Action Buttons */}
            <div className="space-y-3 pt-4">
              {isCompleted && (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <button
                    onClick={handleDownloadDataset}
                    className="w-full py-4 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl font-medium transition-all shadow-md shadow-indigo-600/20 flex items-center justify-center space-x-2 text-sm cursor-pointer"
                  >
                    <Download className="w-4 h-4" />
                    <span>Download CSV</span>
                  </button>
                  <button
                    onClick={handleValidateDataset}
                    className="w-full py-4 bg-emerald-600 hover:bg-emerald-500 text-white rounded-xl font-medium transition-all shadow-md shadow-emerald-600/20 flex items-center justify-center space-x-2 text-sm cursor-pointer"
                  >
                    <ShieldCheck className="w-4 h-4" />
                    <span>Validate This Dataset</span>
                  </button>
                  <button
                    onClick={() => router.push('/release')}
                    className="w-full py-4 bg-slate-900 hover:bg-slate-800 text-white rounded-xl font-medium transition-all shadow-md shadow-slate-900/10 flex items-center justify-center space-x-2 text-sm cursor-pointer"
                  >
                    <span>Open Dataset Page</span>
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              )}
              
              <button
                onClick={resetGenerationState}
                className="w-full py-3.5 bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 rounded-xl font-medium text-sm transition-all cursor-pointer shadow-sm"
              >
                + Generate Another Dataset
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default function GenerationPage() {
  return (
    <Suspense fallback={
      <div className="flex items-center justify-center min-h-[400px]">
        <Loader2 className="w-8 h-8 animate-spin text-indigo-600" />
      </div>
    }>
      <GenerationContent />
    </Suspense>
  )
}
