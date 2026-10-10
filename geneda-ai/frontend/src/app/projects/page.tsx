'use client'

import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { FolderKanban, Database, FileText, Calendar, Loader2, ArrowRight } from 'lucide-react'
import { apiClient } from '@/lib/api'

export default function ProjectsPage() {
  const router = useRouter()
  const [projects, setProjects] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  
  // New Project modal state
  const [showModal, setShowModal] = useState(false)

  useEffect(() => {
    fetchProjects()
  }, [])

  const fetchProjects = async () => {
    try {
      const res = await apiClient.get('/projects/')
      if (res.data.success) {
        setProjects(res.data.data)
      }
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }
  
  const handleOpenProject = (id: string) => {
    localStorage.setItem('geneda_project_id', id)
    router.push('/release') // Or validation depending on state
  }

  return (
    <div className="max-w-6xl mx-auto py-12 animate-in fade-in duration-500">
      <div className="flex items-center justify-between mb-8">
        <div>
          <h2 className="text-3xl font-bold tracking-tight text-slate-900">Projects</h2>
          <p className="text-slate-500 mt-2">Manage your active and completed synthesis projects.</p>
        </div>
        <button 
          onClick={() => setShowModal(true)}
          className="px-6 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl font-medium transition-all shadow-md shadow-indigo-600/20"
        >
          New Project
        </button>
      </div>
      
      {loading ? (
        <div className="flex items-center justify-center p-24">
          <Loader2 className="w-8 h-8 text-indigo-600 animate-spin" />
        </div>
      ) : projects.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-3xl p-16 text-center shadow-sm">
          <div className="w-20 h-20 bg-indigo-50 rounded-2xl flex items-center justify-center mx-auto mb-6">
            <FolderKanban className="w-10 h-10 text-indigo-500" />
          </div>
          <h3 className="text-xl font-bold text-slate-900">No Projects Found</h3>
          <p className="text-slate-500 mt-2 max-w-sm mx-auto">You don't have any saved projects yet. Create a new project to get started.</p>
        </div>
      ) : (
        <div className="grid grid-cols-3 gap-6">
          {projects.map((proj, i) => {
            const isText = proj.generation_mode === 'TEXT_TO_SYNTHETIC'
            return (
              <div key={i} className="bg-white border border-slate-200 rounded-3xl p-6 shadow-sm hover:shadow-md transition-shadow flex flex-col">
                <div className="flex justify-between items-start mb-4">
                  <div className={`p-3 rounded-xl ${isText ? 'bg-amber-50 text-amber-600' : 'bg-blue-50 text-blue-600'}`}>
                    {isText ? <FileText className="w-6 h-6" /> : <Database className="w-6 h-6" />}
                  </div>
                  <span className={`text-[10px] font-bold uppercase tracking-wider px-2.5 py-1 rounded-full ${
                    proj.state === 'COMPLETED' ? 'bg-emerald-50 text-emerald-600 border border-emerald-100' : 
                    proj.state === 'FAILED' ? 'bg-rose-50 text-rose-600 border border-rose-100' :
                    'bg-indigo-50 text-indigo-600 border border-indigo-100'
                  }`}>
                    {proj.state || 'UNKNOWN'}
                  </span>
                </div>
                
                <h3 className="text-lg font-bold text-slate-900 mb-1 line-clamp-1">
                  {isText ? (proj.original_prompt?.substring(0, 40) + '...') : (proj.dataset_name || 'Uploaded Dataset')}
                </h3>
                
                <p className="text-xs font-bold text-slate-500 uppercase tracking-wider mb-4">
                  {isText ? 'TEXT → SYNTHETIC' : 'DATA → SYNTHETIC'}
                </p>
                
                <div className="space-y-2 mb-6 flex-1">
                  <div className="flex justify-between text-sm">
                    <span className="text-slate-500">Rows</span>
                    <span className="font-semibold text-slate-900">{proj.row_count || proj.dataset_rows || 'Unknown'}</span>
                  </div>
                  {proj.created_at && (
                    <div className="flex justify-between text-sm">
                      <span className="text-slate-500">Created</span>
                      <span className="font-semibold text-slate-900 flex items-center">
                        <Calendar className="w-3 h-3 mr-1" />
                        {new Date(proj.created_at).toLocaleDateString()}
                      </span>
                    </div>
                  )}
                </div>
                
                <button 
                  onClick={() => handleOpenProject(proj.project_id)}
                  className="w-full py-2.5 bg-slate-50 hover:bg-slate-100 text-slate-700 rounded-xl text-sm font-bold transition-colors flex items-center justify-center space-x-2"
                >
                  <span>Open Project</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>
            )
          })}
        </div>
      )}

      {/* New Project Modal */}
      {showModal && (
        <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-sm flex items-center justify-center z-50 animate-in fade-in">
          <div className="bg-white rounded-3xl p-8 max-w-lg w-full shadow-2xl relative">
            <button 
              onClick={() => setShowModal(false)}
              className="absolute top-6 right-6 text-slate-400 hover:text-slate-600"
            >
              ✕
            </button>
            <h3 className="text-2xl font-bold text-slate-900 mb-2">New Project</h3>
            <p className="text-slate-500 mb-8">Choose your generation method.</p>
            
            <div className="space-y-4">
              <button 
                onClick={() => {
                  setShowModal(false)
                  router.push('/upload')
                }}
                className="w-full p-6 text-left bg-white border-2 border-slate-100 hover:border-indigo-500 hover:shadow-md rounded-2xl transition-all group"
              >
                <div className="flex items-center space-x-4">
                  <div className="p-3 bg-blue-50 text-blue-600 rounded-xl group-hover:bg-indigo-600 group-hover:text-white transition-colors">
                    <Database className="w-6 h-6" />
                  </div>
                  <div>
                    <h4 className="font-bold text-slate-900 text-lg">Data → Synthetic</h4>
                    <p className="text-slate-500 text-sm mt-1">Upload a real dataset to profile and clone.</p>
                  </div>
                </div>
              </button>
              
              <button 
                onClick={() => {
                  setShowModal(false)
                  router.push('/generation?mode=text')
                }}
                className="w-full p-6 text-left bg-white border-2 border-slate-100 hover:border-indigo-500 hover:shadow-md rounded-2xl transition-all group"
              >
                <div className="flex items-center space-x-4">
                  <div className="p-3 bg-amber-50 text-amber-600 rounded-xl group-hover:bg-indigo-600 group-hover:text-white transition-colors">
                    <FileText className="w-6 h-6" />
                  </div>
                  <div>
                    <h4 className="font-bold text-slate-900 text-lg">Text → Synthetic</h4>
                    <p className="text-slate-500 text-sm mt-1">Describe a dataset in natural language to generate from scratch.</p>
                  </div>
                </div>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
