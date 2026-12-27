import { useEffect, useState } from "react"
import { useNavigate } from "react-router-dom"
import {
  Phone,
  Landmark,
  QrCode,
  Eye,
  EyeOff,
  Send,
  ShieldAlert,
  CheckCircle2,
  AlertTriangle,
  LogOut,
  Lock,
} from "lucide-react"
import { api } from "../api/client"
import { useAuth } from "../context/AuthContext"
import Navbar from "../components/Navbar"
import Footer from "../components/Footer"
import DecisionBadge from "../components/DecisionBadge"

export default function CustomerPortal() {
  const { logout } = useAuth()
  const navigate = useNavigate()

  const [accounts, setAccounts] = useState([])
  const [transactions, setTransactions] = useState([])
  const [sender, setSender] = useState({ balance: 145000, status: "Active" })
  const [balanceVisible, setBalanceVisible] = useState(false)

  // Right panel mode: "pay" | "balance"
  const [mode, setMode] = useState("pay")
  const [payChannel, setPayChannel] = useState("UPI / Bank")

  // Payment form
  const [recipient, setRecipient] = useState("")
  const [amount, setAmount] = useState("")
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState("")

  // New payee confirmation dialog
  const [confirmNewPayee, setConfirmNewPayee] = useState(false)

  // Balance PIN form
  const [pin, setPin] = useState("")
  const [pinError, setPinError] = useState("")
  const [pinSuccess, setPinSuccess] = useState(false)

  // Last transaction result & OTP step-up
  const [lastResult, setLastResult] = useState(null)
  const [otpInput, setOtpInput] = useState("")
  const [otpDone, setOtpDone] = useState(false)

  const refreshData = async () => {
    try {
      const [accs, txs, snd] = await Promise.all([
        api.getAccounts(),
        api.getTransactions(),
        api.getSender(),
      ])
      setAccounts(accs)
      setTransactions(txs)
      setSender(snd)
    } catch (err) {
      console.error("Failed to load portal data", err)
    }
  }

  useEffect(() => {
    refreshData()
  }, [])

  const isKnownPayee = (query) => {
    const q = query.trim().toLowerCase()
    if (!q) return false
    return accounts.some(
      (a) =>
        a.phone.toLowerCase() === q ||
        a.upi.toLowerCase() === q ||
        a.account_num.toLowerCase() === q ||
        a.name.toLowerCase().includes(q)
    )
  }

  const submitPayment = async (skipNewCheck = false) => {
    setError("")
    setLastResult(null)
    setOtpDone(false)
    setOtpInput("")

    const amt = parseFloat(amount)
    if (!recipient.trim()) {
      setError("Please enter a phone number, UPI ID, or account number.")
      return
    }
    if (isNaN(amt) || amt <= 0) {
      setError("Please enter a valid positive amount.")
      return
    }
    if (!skipNewCheck && !isKnownPayee(recipient)) {
      setConfirmNewPayee(true)
      return
    }

    setConfirmNewPayee(false)
    setLoading(true)
    try {
      const res = await api.transact({ recipient: recipient.trim(), amount: amt })
      setLastResult(res)
      await refreshData()
    } catch (err) {
      setError(err.detail || "Transaction failed.")
      await refreshData()
    } finally {
      setLoading(false)
    }
  }

  const handleCheckBalance = async (e) => {
    e.preventDefault()
    setPinError("")
    setPinSuccess(false)
    try {
      const res = await api.checkBalance(pin.trim())
      setSender(res)
      setBalanceVisible(true)
      setPinSuccess(true)
      setPin("")
    } catch (err) {
      setPinError(err.detail || "Incorrect UPI PIN.")
    }
  }

  const handleOtpVerify = async (e) => {
    e.preventDefault()
    if (otpInput.trim().length < 4 || !lastResult) return
    setLoading(true)
    try {
      await api.forceAction(lastResult.tx_id, "APPROVE")
      setOtpDone(true)
      setLastResult((prev) => (prev ? { ...prev, action: "APPROVE", decision: "CLEARED" } : prev))
      await refreshData()
    } catch (err) {
      setError(err.detail || "OTP verification failed.")
    } finally {
      setLoading(false)
    }
  }

  const handleSignOut = () => {
    logout()
    navigate("/")
  }

  const formatINR = (val) =>
    new Intl.NumberFormat("en-IN", {
      style: "currency",
      currency: "INR",
      maximumFractionDigits: 2,
    }).format(val)

  return (
    <div className="min-h-screen flex flex-col bg-neutral-50 text-neutral-900">
      <Navbar
        subtitle="Customer Banking Portal"
        rightSlot={
          <button
            onClick={handleSignOut}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-neutral-300 hover:text-white cursor-pointer"
          >
            <LogOut className="w-3.5 h-3.5" />
            Sign Out
          </button>
        }
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8">
        {sender.status !== "Active" && (
          <div className="mb-6 bg-red-50 border border-red-200 rounded-xl p-4 flex items-start gap-3">
            <ShieldAlert className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
            <div>
              <h3 className="text-sm font-bold text-red-900">
                Account Temporarily Frozen by Fraud Switch
              </h3>
              <p className="text-xs text-red-700 mt-0.5">
                Outgoing transfers are suspended due to a high-risk anomaly. Please contact
                SOC compliance or wait for analyst review.
              </p>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* LEFT COLUMN: Wallet Card + Recent Activity */}
          <div className="lg:col-span-5 space-y-6">
            {/* PhonePe-style Dark Gradient Wallet Card */}
            <div className="rounded-2xl bg-gradient-to-br from-neutral-950 via-neutral-900 to-neutral-800 text-white p-6 shadow-md border border-neutral-800">
              <div className="flex items-start justify-between">
                <div>
                  <p className="text-[11px] uppercase tracking-widest text-neutral-400 font-semibold">
                    HDFC Premier Banking
                  </p>
                  <h2 className="text-lg font-bold mt-0.5">Vardhan (#104293)</h2>
                </div>
                <span
                  className={`px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${
                    sender.status === "Active"
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                      : "bg-red-500/20 text-red-300 border border-red-500/30"
                  }`}
                >
                  {sender.status}
                </span>
              </div>

              <div className="mt-6 pt-5 border-t border-white/10 flex items-center justify-between">
                <div>
                  <p className="text-[11px] text-neutral-400">Available Balance</p>
                  <p className="text-2xl font-bold tracking-tight mt-0.5 font-mono">
                    {balanceVisible ? formatINR(sender.balance) : "₹ ••••••"}
                  </p>
                </div>
                <button
                  onClick={() => {
                    if (balanceVisible) {
                      setBalanceVisible(false)
                    } else {
                      setMode("balance")
                    }
                  }}
                  className="inline-flex items-center gap-1.5 text-xs bg-white/10 hover:bg-white/20 px-3 py-1.5 rounded-lg transition-colors cursor-pointer"
                >
                  {balanceVisible ? (
                    <>
                      <EyeOff className="w-3.5 h-3.5" /> Hide
                    </>
                  ) : (
                    <>
                      <Eye className="w-3.5 h-3.5" /> View
                    </>
                  )}
                </button>
              </div>

              {/* 2x2 Action Grid */}
              <div className="grid grid-cols-2 gap-2.5 mt-6">
                <button
                  onClick={() => {
                    setMode("pay")
                    setPayChannel("Phone Number")
                  }}
                  className="flex items-center gap-2.5 bg-white/10 hover:bg-white/15 border border-white/10 rounded-xl p-3 text-left transition-colors cursor-pointer"
                >
                  <Phone className="w-4 h-4 text-neutral-200 shrink-0" />
                  <span className="text-xs font-medium">To Phone Number</span>
                </button>
                <button
                  onClick={() => {
                    setMode("pay")
                    setPayChannel("Bank / UPI")
                  }}
                  className="flex items-center gap-2.5 bg-white/10 hover:bg-white/15 border border-white/10 rounded-xl p-3 text-left transition-colors cursor-pointer"
                >
                  <Landmark className="w-4 h-4 text-neutral-200 shrink-0" />
                  <span className="text-xs font-medium">To Bank / UPI</span>
                </button>
                <button
                  onClick={() => {
                    setMode("pay")
                    setPayChannel("QR Merchant")
                    setRecipient("freshmart.groceries@icici")
                  }}
                  className="flex items-center gap-2.5 bg-white/10 hover:bg-white/15 border border-white/10 rounded-xl p-3 text-left transition-colors cursor-pointer"
                >
                  <QrCode className="w-4 h-4 text-neutral-200 shrink-0" />
                  <span className="text-xs font-medium">Scan & Pay QR</span>
                </button>
                <button
                  onClick={() => setMode("balance")}
                  className="flex items-center gap-2.5 bg-white/10 hover:bg-white/15 border border-white/10 rounded-xl p-3 text-left transition-colors cursor-pointer"
                >
                  <Lock className="w-4 h-4 text-neutral-200 shrink-0" />
                  <span className="text-xs font-medium">Check Balance</span>
                </button>
              </div>
            </div>

            {/* Recent Transactions */}
            <div className="bg-white border border-neutral-200 rounded-2xl p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-sm font-bold text-black">Recent Transfers</h3>
                <span className="text-[11px] text-neutral-400">
                  {transactions.length} recorded
                </span>
              </div>

              {transactions.length === 0 ? (
                <p className="text-xs text-neutral-400 py-6 text-center">
                  No transfers initiated in this session yet.
                </p>
              ) : (
                <div className="divide-y divide-neutral-100 max-h-72 overflow-y-auto">
                  {transactions.slice(0, 8).map((tx) => (
                    <div
                      key={tx.tx_id}
                      className="py-3 flex items-center justify-between gap-3"
                    >
                      <div className="min-w-0">
                        <p className="text-xs font-semibold text-neutral-900 truncate">
                          {tx.dest_name || tx.destination}
                        </p>
                        <p className="text-[11px] text-neutral-400 font-mono">
                          {tx.tx_id} • {tx.timestamp}
                        </p>
                      </div>
                      <div className="text-right shrink-0">
                        <p className="text-xs font-bold text-neutral-900 font-mono">
                          {formatINR(tx.amount)}
                        </p>
                        <div className="mt-1">
                          <DecisionBadge decision={tx.decision} compact />
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* RIGHT COLUMN: Payment / Balance Flow */}
          <div className="lg:col-span-7">
            <div className="bg-white border border-neutral-200 rounded-2xl p-6 sm:p-8 shadow-sm">
              <div className="flex items-center justify-between border-b border-neutral-100 pb-4 mb-6">
                <div>
                  <h2 className="text-lg font-bold text-black">
                    {mode === "balance" ? "Verify UPI PIN" : `Send Money (${payChannel})`}
                  </h2>
                  <p className="text-xs text-neutral-500 mt-0.5">
                    {mode === "balance"
                      ? "Enter your 6-digit UPI PIN (demo PIN: 123456) to reveal balance."
                      : "Every transfer is screened in real time by the ScamSentry STAR-Fraud Engine."}
                  </p>
                </div>
                <div className="flex gap-1.5">
                  <button
                    onClick={() => setMode("pay")}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer ${
                      mode === "pay"
                        ? "bg-black text-white"
                        : "bg-neutral-100 text-neutral-600 hover:text-black"
                    }`}
                  >
                    Transfer
                  </button>
                  <button
                    onClick={() => setMode("balance")}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer ${
                      mode === "balance"
                        ? "bg-black text-white"
                        : "bg-neutral-100 text-neutral-600 hover:text-black"
                    }`}
                  >
                    Balance
                  </button>
                </div>
              </div>

              {mode === "balance" ? (
                <form onSubmit={handleCheckBalance} className="space-y-4 max-w-sm">
                  <div>
                    <label className="block text-xs font-semibold text-neutral-700 mb-1.5">
                      6-Digit UPI PIN
                    </label>
                    <input
                      type="password"
                      maxLength={6}
                      value={pin}
                      onChange={(e) => setPin(e.target.value)}
                      placeholder="Enter 123456"
                      className="w-full px-3.5 py-2.5 text-sm border border-neutral-300 rounded-lg focus:outline-none focus:border-black font-mono tracking-widest"
                      required
                    />
                  </div>
                  {pinError && <p className="text-xs text-red-600 font-medium">{pinError}</p>}
                  {pinSuccess && (
                    <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-3 text-xs text-emerald-800 font-medium">
                      PIN verified. Available balance:{" "}
                      <span className="font-bold font-mono">{formatINR(sender.balance)}</span>
                    </div>
                  )}
                  <button
                    type="submit"
                    className="bg-black text-white text-xs font-semibold px-5 py-2.5 rounded-lg hover:bg-neutral-800 transition-colors cursor-pointer"
                  >
                    Reveal Balance
                  </button>
                </form>
              ) : (
                <div className="space-y-6">
                  {/* Saved Contacts Row */}
                  <div>
                    <p className="text-xs font-semibold text-neutral-600 mb-2.5">
                      Quick Select Saved Contacts
                    </p>
                    <div className="flex flex-wrap gap-2">
                      {accounts.map((acc) => (
                        <button
                          key={acc.id}
                          type="button"
                          onClick={() => {
                            setRecipient(acc.upi)
                            setConfirmNewPayee(false)
                          }}
                          className={`px-3 py-2 rounded-xl border text-left transition-colors cursor-pointer max-w-full overflow-hidden ${
                            recipient === acc.upi
                              ? "border-black bg-neutral-900 text-white"
                              : "border-neutral-200 bg-neutral-50 hover:border-neutral-400 text-neutral-800"
                          }`}
                        >
                          <div className="text-xs font-semibold truncate">{acc.name}</div>
                          <div
                            className={`text-[10px] font-mono truncate ${
                              recipient === acc.upi ? "text-neutral-300" : "text-neutral-500"
                            }`}
                          >
                            {acc.upi}
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Form Inputs */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-neutral-700 mb-1.5">
                        Recipient (Phone, UPI ID, or Account #)
                      </label>
                      <input
                        type="text"
                        value={recipient}
                        onChange={(e) => {
                          setRecipient(e.target.value)
                          setConfirmNewPayee(false)
                        }}
                        placeholder="e.g. freshmart.groceries@icici"
                        className="w-full px-3.5 py-2.5 text-sm border border-neutral-300 rounded-lg focus:outline-none focus:border-black font-mono"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-semibold text-neutral-700 mb-1.5">
                        Amount (INR ₹)
                      </label>
                      <input
                        type="number"
                        min="1"
                        step="any"
                        value={amount}
                        onChange={(e) => setAmount(e.target.value)}
                        placeholder="e.g. 2500"
                        className="w-full px-3.5 py-2.5 text-sm border border-neutral-300 rounded-lg focus:outline-none focus:border-black font-mono"
                      />
                    </div>
                  </div>

                  {error && (
                    <div className="bg-red-50 border border-red-200 rounded-lg p-3 text-xs text-red-700 font-medium">
                      {error}
                    </div>
                  )}

                  {/* New Payee Confirmation Dialog */}
                  {confirmNewPayee && (
                    <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 space-y-3">
                      <div className="flex items-start gap-2.5">
                        <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                        <div>
                          <p className="text-xs font-bold text-amber-900">
                            Unrecognized / New Payee Confirmation
                          </p>
                          <p className="text-xs text-amber-800 mt-0.5">
                            <span className="font-mono font-semibold">{recipient}</span> is not in
                            your saved contacts. Confirm you want to authorize{" "}
                            <span className="font-mono font-semibold">
                              {formatINR(parseFloat(amount) || 0)}
                            </span>
                            .
                          </p>
                        </div>
                      </div>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={() => submitPayment(true)}
                          className="bg-black text-white text-xs font-semibold px-4 py-2 rounded-lg hover:bg-neutral-800 cursor-pointer"
                        >
                          Confirm & Proceed
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmNewPayee(false)}
                          className="bg-white border border-neutral-300 text-neutral-700 text-xs font-semibold px-4 py-2 rounded-lg hover:bg-neutral-100 cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}

                  {!confirmNewPayee && (
                    <button
                      type="button"
                      disabled={loading || sender.status !== "Active"}
                      onClick={() => submitPayment(false)}
                      className="inline-flex items-center justify-center gap-2 bg-black text-white text-xs font-semibold px-6 py-3 rounded-lg hover:bg-neutral-800 disabled:opacity-40 transition-colors cursor-pointer"
                    >
                      <Send className="w-3.5 h-3.5" />
                      {loading ? "Screening & Processing..." : "Authorize & Pay"}
                    </button>
                  )}

                  {/* Transaction Outcome & OTP Step-up */}
                  {lastResult && (
                    <div
                      className={`rounded-xl border p-5 space-y-3 ${
                        lastResult.decision === "CLEARED"
                          ? "bg-emerald-50/70 border-emerald-200"
                          : lastResult.decision === "WARNED"
                          ? "bg-amber-50/70 border-amber-200"
                          : "bg-red-50/70 border-red-200"
                      }`}
                    >
                      <div className="flex items-center justify-between flex-wrap gap-2">
                        <div className="flex items-center gap-2">
                          {lastResult.decision === "CLEARED" ? (
                            <CheckCircle2 className="w-5 h-5 text-emerald-600" />
                          ) : lastResult.decision === "WARNED" ? (
                            <AlertTriangle className="w-5 h-5 text-amber-600" />
                          ) : (
                            <ShieldAlert className="w-5 h-5 text-red-600" />
                          )}
                          <span className="text-sm font-bold text-black">
                            {lastResult.decision === "CLEARED"
                              ? "Payment Cleared"
                              : lastResult.decision === "WARNED"
                              ? "Step-Up Verification Required"
                              : "Payment Stopped & Account Frozen"}
                          </span>
                        </div>
                        <DecisionBadge
                          decision={lastResult.decision}
                          riskPct={lastResult.risk_pct}
                        />
                      </div>

                      <div className="text-xs text-neutral-700 grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
                        <div>
                          <span className="text-neutral-500 block">Ref ID</span>
                          <span className="font-mono font-semibold">{lastResult.tx_id}</span>
                        </div>
                        <div>
                          <span className="text-neutral-500 block">Recipient</span>
                          <span className="font-semibold">{lastResult.dest_name}</span>
                        </div>
                        <div>
                          <span className="text-neutral-500 block">Amount</span>
                          <span className="font-mono font-semibold">
                            {formatINR(lastResult.amount)}
                          </span>
                        </div>
                        <div>
                          <span className="text-neutral-500 block">Switch Latency</span>
                          <span className="font-mono font-semibold">
                            {lastResult.latency_ms} ms
                          </span>
                        </div>
                      </div>

                      {lastResult.action === "STEP_UP_MFA" && !otpDone && (
                        <form
                          onSubmit={handleOtpVerify}
                          className="pt-3 border-t border-amber-200 flex flex-wrap items-center gap-3"
                        >
                          <input
                            type="text"
                            maxLength={6}
                            value={otpInput}
                            onChange={(e) => setOtpInput(e.target.value)}
                            placeholder="Enter 6-digit OTP (e.g. 482910)"
                            className="px-3 py-2 text-xs bg-white border border-amber-300 rounded-lg font-mono focus:outline-none focus:border-black"
                            required
                          />
                          <button
                            type="submit"
                            className="bg-black text-white text-xs font-semibold px-4 py-2 rounded-lg hover:bg-neutral-800 cursor-pointer"
                          >
                            Verify OTP & Complete
                          </button>
                        </form>
                      )}

                      {otpDone && (
                        <p className="text-xs font-semibold text-emerald-700">
                          OTP verified. Payment has been cleared.
                        </p>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </main>

      <Footer />
    </div>
  )
}
