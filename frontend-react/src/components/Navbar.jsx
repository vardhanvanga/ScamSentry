import { Shield } from "lucide-react"

export default function Navbar({ subtitle = "STAR-Fraud Engine", rightSlot = null }) {
  return (
    <header className="w-full bg-black text-white border-b border-neutral-800 sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-7 h-7 rounded-md bg-white text-black flex items-center justify-center">
            <Shield className="w-4 h-4 stroke-[2.2]" />
          </div>
          <div className="flex items-baseline gap-2.5">
            <span className="font-bold tracking-wider text-sm uppercase">
              SCAM SENTINEL
            </span>
            <span className="hidden sm:inline text-xs text-neutral-400 font-medium">
              {subtitle}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-4">
          {rightSlot}
          <div className="flex items-center gap-2 text-xs text-neutral-300 bg-neutral-900 border border-neutral-800 px-2.5 py-1 rounded-full">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            <span className="font-medium">Switch Online</span>
          </div>
        </div>
      </div>
    </header>
  )
}
