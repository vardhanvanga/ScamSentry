import { useNavigate, useLocation } from "react-router-dom"
import { Activity, Users, Cpu, LogOut } from "lucide-react"
import { useAuth } from "../context/AuthContext"

const TABS = [
  { label: "Switch Monitor", path: "/employee/dashboard", icon: Activity },
  { label: "Accounts & Statements", path: "/employee/accounts", icon: Users },
  { label: "About & Specs", path: "/employee/about", icon: Cpu },
]

export default function EmployeeNav() {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const { logout } = useAuth()

  const handleSignOut = () => {
    logout()
    navigate("/")
  }

  return (
    <div className="bg-white border-b border-neutral-200">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 flex flex-wrap items-center justify-between gap-3 py-2.5">
        <div className="flex items-center gap-1.5 flex-wrap">
          {TABS.map(({ label, path, icon: Icon }) => {
            const active = pathname === path
            return (
              <button
                key={path}
                onClick={() => navigate(path)}
                className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
                  active
                    ? "bg-black text-white"
                    : "text-neutral-600 hover:text-black hover:bg-neutral-100"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            )
          })}
        </div>

        <button
          onClick={handleSignOut}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-neutral-600 hover:text-red-600 hover:bg-red-50 transition-colors cursor-pointer"
        >
          <LogOut className="w-3.5 h-3.5" />
          Sign Out
        </button>
      </div>
    </div>
  )
}
