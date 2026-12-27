import { useState } from "react"
import { useNavigate, Link } from "react-router-dom"
import { ArrowLeft, Lock } from "lucide-react"
import { useAuth } from "../context/AuthContext"
import Navbar from "../components/Navbar"
import Footer from "../components/Footer"

export default function CustomerLogin() {
  const [accountNumber, setAccountNumber] = useState("9823-102938")
  const [password, setPassword] = useState("••••••••")
  const [remember, setRemember] = useState(true)
  const { login } = useAuth()
  const navigate = useNavigate()

  const handleSubmit = (e) => {
    e.preventDefault()
    if (!accountNumber.trim() || !password.trim()) return
    login("customer")
    navigate("/customer/dashboard")
  }

  return (
    <div className="min-h-screen flex flex-col bg-neutral-50 text-neutral-900">
      <Navbar subtitle="Customer Banking Sign In" />

      <main className="flex-1 flex items-center justify-center px-4 py-12">
        <div className="w-full max-w-md bg-white border border-neutral-200 rounded-2xl shadow-sm p-8">
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 text-xs text-neutral-500 hover:text-black mb-6"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Portal Selection
          </Link>

          <div className="mb-6">
            <h1 className="text-xl font-bold text-black">Customer Sign In</h1>
            <p className="text-xs text-neutral-500 mt-1">
              HDFC Premier Banking — Vardhan (#104293)
            </p>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-neutral-700 mb-1.5">
                Account Number
              </label>
              <input
                type="text"
                value={accountNumber}
                onChange={(e) => setAccountNumber(e.target.value)}
                className="w-full px-3.5 py-2.5 text-sm border border-neutral-300 rounded-lg focus:outline-none focus:border-black font-mono"
                required
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-neutral-700 mb-1.5">
                Password
              </label>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full px-3.5 py-2.5 text-sm border border-neutral-300 rounded-lg focus:outline-none focus:border-black"
                required
              />
            </div>

            <div className="flex items-center justify-between text-xs">
              <label className="inline-flex items-center gap-2 text-neutral-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={remember}
                  onChange={(e) => setRemember(e.target.checked)}
                  className="rounded border-neutral-300 accent-black"
                />
                Remember this device
              </label>
              <a
                href="#forgot"
                onClick={(e) => e.preventDefault()}
                className="text-neutral-500 hover:text-black underline"
              >
                Forgot password?
              </a>
            </div>

            <button
              type="submit"
              className="w-full inline-flex items-center justify-center gap-2 bg-black text-white text-xs font-semibold py-3 rounded-lg hover:bg-neutral-800 transition-colors cursor-pointer mt-2"
            >
              <Lock className="w-3.5 h-3.5" />
              Sign In to Customer Portal
            </button>
          </form>
        </div>
      </main>

      <Footer />
    </div>
  )
}
