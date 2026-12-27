import { useNavigate } from "react-router-dom"
import { ArrowRight, User, ShieldCheck } from "lucide-react"
import Navbar from "../components/Navbar"
import Footer from "../components/Footer"

export default function WelcomePage() {
  const navigate = useNavigate()

  return (
    <div className="min-h-screen flex flex-col bg-neutral-50 text-neutral-900">
      <Navbar subtitle="Real-Time Payment Switch & Fraud Intelligence" />

      <main className="flex-1 flex items-center justify-center px-4 py-12">
        <div className="w-full max-w-3xl bg-white border border-neutral-200 rounded-2xl shadow-sm p-8 sm:p-10">
          <div className="text-center mb-8">
            <p className="text-[11px] font-semibold uppercase tracking-widest text-neutral-400 mb-2">
              Enterprise Banking Gateway
            </p>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-black">
              Welcome to ScamSentry
            </h1>
            <p className="text-sm text-neutral-500 mt-2">
              Select your portal to access real-time UPI payments or SOC fraud operations.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {/* Customer Portal Card */}
            <div className="border border-neutral-200 rounded-xl p-6 flex flex-col justify-between hover:border-black transition-colors bg-white">
              <div>
                <div className="w-11 h-11 rounded-full bg-black text-white flex items-center justify-center mb-4">
                  <User className="w-5 h-5" />
                </div>
                <h2 className="text-lg font-bold text-black">Customer Portal</h2>
                <p className="text-xs text-neutral-500 mt-1.5 leading-relaxed">
                  Send instant UPI & bank transfers, check wallet balances, and complete
                  real-time step-up verification protected by STAR-Fraud AI.
                </p>
              </div>
              <button
                onClick={() => navigate("/customer/login")}
                className="mt-6 w-full inline-flex items-center justify-center gap-2 bg-black text-white text-xs font-semibold py-2.5 px-4 rounded-lg hover:bg-neutral-800 transition-colors cursor-pointer"
              >
                Continue as Customer
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>

            {/* Employee / SOC Portal Card */}
            <div className="border border-neutral-200 rounded-xl p-6 flex flex-col justify-between hover:border-black transition-colors bg-white">
              <div>
                <div className="w-11 h-11 rounded-full border-2 border-black text-black flex items-center justify-center mb-4">
                  <ShieldCheck className="w-5 h-5" />
                </div>
                <h2 className="text-lg font-bold text-black">Employee / SOC Portal</h2>
                <p className="text-xs text-neutral-500 mt-1.5 leading-relaxed">
                  Monitor live payment switch traffic, inspect SHAP risk explanations,
                  manage KYC ledgers, and execute manual compliance overrides.
                </p>
              </div>
              <button
                onClick={() => navigate("/employee/login")}
                className="mt-6 w-full inline-flex items-center justify-center gap-2 border border-black text-black text-xs font-semibold py-2.5 px-4 rounded-lg hover:bg-neutral-100 transition-colors cursor-pointer"
              >
                Continue as Employee
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      </main>

      <Footer />
    </div>
  )
}
