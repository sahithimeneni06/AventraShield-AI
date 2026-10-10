'use client'

import { LayoutGrid } from 'lucide-react'

export default function WorkspacePage() {
  return (
    <div className="max-w-5xl mx-auto py-12 animate-in fade-in duration-500">
      <div className="flex items-center justify-between mb-8">
        <div>
          <h2 className="text-3xl font-bold tracking-tight text-slate-900">Workspace</h2>
          <p className="text-slate-500 mt-2">Configure your environment and team settings.</p>
        </div>
      </div>
      
      <div className="bg-white border border-slate-200 rounded-3xl p-16 text-center shadow-sm">
        <div className="w-20 h-20 bg-indigo-50 rounded-2xl flex items-center justify-center mx-auto mb-6">
          <LayoutGrid className="w-10 h-10 text-indigo-500" />
        </div>
        <h3 className="text-xl font-bold text-slate-900">Workspace Settings</h3>
        <p className="text-slate-500 mt-2 max-w-sm mx-auto">Global workspace configurations, member access, and resource management will be available here.</p>
      </div>
    </div>
  )
}
