'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { 
  LayoutDashboard, 
  FolderGit2,
  Database,
  Cpu, 
  ShieldCheck, 
  Activity,
  RefreshCw, 
  Download,
  Radio
} from 'lucide-react'

const navItems = [
  { name: 'Overview', href: '/', icon: LayoutDashboard },
  { name: 'Projects', href: '/projects', icon: FolderGit2 },
  { name: 'Data Workspace', href: '/workspace', icon: Database },
  { name: 'Generate', href: '/generation', icon: Cpu },
  { name: 'Synthetic Stream', href: '/stream', icon: Radio },
  { name: 'Validation', href: '/validation', icon: ShieldCheck },
  { name: 'Refinement', href: '/refinement', icon: RefreshCw },
  { name: 'Release', href: '/release', icon: Download },
]

export function Sidebar() {
  const pathname = usePathname()

  return (
    <div className="w-64 bg-white border-r border-slate-200 flex flex-col h-full shadow-sm z-10 relative">
      <div className="p-6 pb-2">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Aventra Shield
        </h1>
        <div className="flex items-center space-x-2 mt-1.5">
          <div className="w-1.5 h-1.5 rounded-full bg-indigo-500"></div>
          <p className="text-[11px] text-slate-500 uppercase tracking-widest font-semibold">
            GenEDA Engine
          </p>
        </div>
      </div>
      
      <div className="px-6 py-4">
        <div className="h-px w-full bg-slate-100"></div>
      </div>
      
      <nav className="flex-1 px-4 space-y-1">
        {navItems.map((item) => {
          const isActive = pathname === item.href || (pathname === '/upload' && item.href === '/projects')
          const Icon = item.icon
          
          return (
            <Link
              key={item.name}
              href={item.href}
              className={`flex items-center space-x-3 px-3 py-2.5 rounded-lg transition-all duration-200 ${
                isActive 
                  ? 'bg-indigo-50 text-indigo-700 font-medium' 
                  : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900 font-medium'
              }`}
            >
              <Icon size={18} strokeWidth={isActive ? 2.5 : 2} className={isActive ? 'text-indigo-600' : 'text-slate-400'} />
              <span>{item.name}</span>
            </Link>
          )
        })}
      </nav>
      
      <div className="p-4 m-4 rounded-xl bg-slate-50 border border-slate-200">
        <div className="flex items-center space-x-3">
          <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></div>
          <span className="text-xs text-slate-600 font-medium tracking-wide">System Protected</span>
        </div>
      </div>
    </div>
  )
}
