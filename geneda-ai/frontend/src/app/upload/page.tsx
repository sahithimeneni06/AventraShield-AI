'use client'

import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { Upload as UploadIcon, File as FileIcon, CheckCircle2, AlertCircle } from 'lucide-react'
import { apiClient } from '@/lib/api'

export default function UploadPage() {
  const router = useRouter()
  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState<any>(null)

  useEffect(() => {
    // Clear stale project ID when starting a new project
    localStorage.removeItem('geneda_project_id')
  }, [])

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0])
      setError(null)
      setSuccess(null)
    }
  }

  const handleUpload = async () => {
    if (!file) return

    setLoading(true)
    setError(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await apiClient.post('/datasets/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      
      setSuccess(response.data.data)
      
      // Save project id to local storage to persist across pages for the demo
      localStorage.setItem('geneda_project_id', response.data.data.project_id)
      
      setTimeout(() => {
        router.push('/profiling')
      }, 2000)
    } catch (err: any) {
      setError(err.message || 'Failed to upload dataset')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-4xl mx-auto space-y-8 animate-in fade-in duration-500">
      <div>
        <h2 className="text-3xl font-bold tracking-tight text-slate-900">Upload Dataset</h2>
        <p className="text-slate-500 mt-2">Upload your raw dataset (CSV, XLSX, JSON) up to 100MB.</p>
      </div>

      <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm">
        <div className="border-2 border-dashed border-slate-200 rounded-2xl p-12 flex flex-col items-center justify-center text-center hover:bg-slate-50 transition-colors">
          <UploadIcon className="w-12 h-12 text-slate-400 mb-4" />
          <h3 className="text-lg font-medium text-slate-900">Drag and drop your file here</h3>
          <p className="text-slate-500 mt-1 mb-6">or click to browse from your computer</p>
          
          <input 
            type="file" 
            id="file-upload" 
            className="hidden" 
            accept=".csv,.xlsx,.xls,.json"
            onChange={handleFileChange}
          />
          <label 
            htmlFor="file-upload" 
            className="px-6 py-3 bg-white border border-slate-200 hover:bg-slate-50 text-slate-700 rounded-xl font-medium cursor-pointer transition-colors shadow-sm"
          >
            Select File
          </label>
        </div>

        {file && (
          <div className="mt-6 p-4 bg-white border border-slate-200 rounded-xl flex items-center justify-between shadow-sm">
            <div className="flex items-center space-x-4">
              <div className="w-10 h-10 bg-indigo-50 rounded-lg flex items-center justify-center">
                <FileIcon className="w-5 h-5 text-indigo-600" />
              </div>
              <div>
                <p className="font-medium text-slate-900">{file.name}</p>
                <p className="text-xs text-slate-500">{(file.size / (1024 * 1024)).toFixed(2)} MB</p>
              </div>
            </div>
            
            <button 
              onClick={handleUpload}
              disabled={loading || !!success}
              className={`px-6 py-2 rounded-xl font-medium transition-colors ${
                loading || success 
                  ? 'bg-indigo-100 text-indigo-400 cursor-not-allowed' 
                  : 'bg-indigo-600 hover:bg-indigo-500 text-white shadow-md shadow-indigo-600/20'
              }`}
            >
              {loading ? 'Uploading...' : success ? 'Uploaded' : 'Upload File'}
            </button>
          </div>
        )}

        {error && (
          <div className="mt-6 p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-center space-x-3 text-rose-700 shadow-sm">
            <AlertCircle className="w-5 h-5 flex-shrink-0" />
            <p className="font-medium">{error}</p>
          </div>
        )}

        {success && (
          <div className="mt-6 p-6 bg-emerald-50 border border-emerald-200 rounded-2xl shadow-sm">
            <div className="flex items-center space-x-3 text-emerald-700 mb-6">
              <CheckCircle2 className="w-6 h-6 flex-shrink-0" />
              <p className="font-semibold text-lg">Upload successful!</p>
            </div>
            <div className="grid grid-cols-2 gap-4 text-sm bg-white p-5 rounded-xl border border-emerald-100 shadow-sm">
              <div>
                <span className="text-slate-500 block mb-1">Rows</span>
                <span className="text-slate-900 font-semibold text-lg">{success.rows}</span>
              </div>
              <div>
                <span className="text-slate-500 block mb-1">Columns</span>
                <span className="text-slate-900 font-semibold text-lg">{success.columns}</span>
              </div>
            </div>
            <p className="text-xs text-slate-500 mt-5 text-center font-medium uppercase tracking-wider">Redirecting to Profiling...</p>
          </div>
        )}
      </div>
    </div>
  )
}
