'use client'

import { useRouter } from 'next/navigation'
import { ShieldCheck, Database, Cpu, Activity, RefreshCw, ArrowRight } from 'lucide-react'

export default function Dashboard() {
  const router = useRouter()
  
  const handleCreateProject = () => {
    localStorage.removeItem('geneda_project_id')
    router.push('/generation')
  }
  
  return (
    <div className="max-w-5xl mx-auto space-y-12 animate-in fade-in duration-500 py-10">
      <div className="text-center space-y-4">
        <div className="inline-flex items-center justify-center p-3 bg-indigo-50 rounded-2xl mb-2">
          <ShieldCheck className="w-8 h-8 text-indigo-600" />
        </div>
        <h2 className="text-4xl font-bold tracking-tight text-slate-900">Aventra Shield</h2>
        <p className="text-slate-500 text-xl max-w-2xl mx-auto leading-relaxed">
          Turn sensitive data into safe intelligence.
        </p>
      </div>
      
      <div className="bg-white border border-slate-200 rounded-3xl p-10 shadow-sm relative overflow-hidden">
        <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-indigo-500 via-purple-500 to-emerald-500"></div>
        
        <div className="grid grid-cols-5 gap-4 relative z-10 py-8">
          <FlowStep icon={<Database className="w-6 h-6" />} title="UNDERSTAND" desc="Profile real data" />
          <FlowStep icon={<Cpu className="w-6 h-6" />} title="GENERATE" desc="Synthesize patterns" />
          <FlowStep icon={<Activity className="w-6 h-6" />} title="VALIDATE" desc="Privacy & Quality" />
          <FlowStep icon={<RefreshCw className="w-6 h-6" />} title="REFINE" desc="Targeted repairs" />
          <FlowStep icon={<ShieldCheck className="w-6 h-6" />} title="PROTECT" desc="Safe release" isLast />
        </div>
        
        <div className="mt-12 flex justify-center">
          <button 
            onClick={handleCreateProject}
            className="group px-8 py-4 bg-slate-900 hover:bg-slate-800 text-white rounded-xl font-medium transition-all shadow-lg shadow-slate-900/10 flex items-center justify-center space-x-3"
          >
            <span>Create New Project</span>
            <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
          </button>
        </div>
      </div>
      
      <div className="grid grid-cols-2 gap-6 pt-4">
        <div className="p-6 bg-slate-50 rounded-2xl border border-slate-200/60">
          <h3 className="font-semibold text-slate-900 mb-2">Adaptive Refinement</h3>
          <p className="text-slate-600 text-sm leading-relaxed">
            The GenEDA Engine automatically isolates structural weaknesses and iteratively regenerates localized multivariate relationships without destroying privacy.
          </p>
        </div>
        <div className="p-6 bg-slate-50 rounded-2xl border border-slate-200/60">
          <h3 className="font-semibold text-slate-900 mb-2">Enterprise Privacy</h3>
          <p className="text-slate-600 text-sm leading-relaxed">
            Rigorous exact-overlap evaluation guarantees that synthetic entities cannot be deterministically mapped back to your original source data.
          </p>
        </div>
      </div>
    </div>
  )
}

function FlowStep({ icon, title, desc, isLast = false }: { icon: React.ReactNode, title: string, desc: string, isLast?: boolean }) {
  return (
    <div className="flex flex-col items-center text-center relative group">
      <div className="w-14 h-14 rounded-2xl bg-slate-50 border border-slate-200 flex items-center justify-center text-slate-600 mb-4 group-hover:bg-indigo-50 group-hover:text-indigo-600 group-hover:border-indigo-200 transition-colors z-10 relative">
        {icon}
      </div>
      <h4 className="text-sm font-bold text-slate-900 tracking-wider mb-1">{title}</h4>
      <p className="text-xs text-slate-500">{desc}</p>
      
      {!isLast && (
        <div className="absolute top-7 left-[60%] w-[80%] h-px bg-slate-200 -z-0 group-hover:bg-indigo-200 transition-colors">
          <div className="absolute right-0 top-1/2 -translate-y-1/2 translate-x-1/2 w-2 h-2 rounded-full bg-slate-200 group-hover:bg-indigo-300"></div>
        </div>
      )}
    </div>
  )
}
