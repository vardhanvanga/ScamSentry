import { useEffect, useState } from "react"
import { RefreshCw, ShieldAlert, CheckCircle, AlertTriangle, Ban } from "lucide-react"
import { api } from "../api/client"
import Navbar from "../components/Navbar"
import EmployeeNav from "../components/EmployeeNav"
import Footer from "../components/Footer"
import DecisionBadge from "../components/DecisionBadge"
import ShapChart from "../components/ShapChart"

const FILTERS = [
  { label: "All", value: "ALL" },
  { label: "Stopped", value: "FLAG_HIGH_RISK" },
  { label: "Warned", value: "STEP_UP_MFA" },
  { label: "Cleared", value: "APPROVE" },
]

export default function EmployeeDashboard() {
  const [transactions, setTransactions] = useState([])
  const [blacklist, setBlacklist] = useState([])
  const [filter, setFilter] = useState("ALL")
  const [selectedTxId, setSelectedTxId] = useState("")
  const [syncing, setSyncing] = useState(false)
  const [actionMsg, setActionMsg] = useState("")

  const loadData = async (activeFilter = filter) => {
    setSyncing(true)
    try {
      const [txs, bl] = await Promise.all([
        api.getTransactions(activeFilter === "ALL" ? undefined : activeFilter),
        api.getBlacklist(),
      ])
      setTransactions(txs)
      setBlacklist(bl)
      if (txs.length > 0 && !txs.some((t) => t.tx_id === selectedTxId)) {
        setSelectedTxId(txs[0].tx_id)
      }
    } catch (err) {
      console.error("Sync failed", err)
    } finally {
      setSyncing(false)
    }
  }

  useEffect(() => {
    loadData(filter)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filter])

  const selectedTx = transactions.find((t) => t.tx_id === selectedTxId) || transactions[0] || null

  const handleOverride = async (action) => {
    if (!selectedTx) return
    setActionMsg("")
    try {
      await api.forceAction(selectedTx.tx_id, action)
      setActionMsg(`Updated ${selectedTx.tx_id} to ${action}`)
      await loadData(filter)
    } catch (err) {
      setActionMsg(err.detail || "Action override failed")
    }
  }

  const formatINR = (val) =>
    new Intl.NumberFormat("en-IN", {
      style: "currency",
      currency: "INR",
      maximumFractionDigits: 2,
    }).format(val)

  return (
    <div className="min-h-screen flex flex-col bg-neutral-50 text-neutral-900">
      <Navbar subtitle="SOC Payment Switch Monitor" />
      <EmployeeNav />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8 space-y-6">
        {/* Header & Filter Bar */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold text-black">Live Payment Switch Feed</h1>
            <p className="text-xs text-neutral-500 mt-0.5">
              Real-time transaction triage, SHAP risk attribution, and manual SOC overrides
            </p>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <div className="inline-flex bg-white border border-neutral-200 rounded-lg p-1">
              {FILTERS.map((f) => (
                <button
                  key={f.value}
                  onClick={() => setFilter(f.value)}
                  className={`px-3 py-1 rounded-md text-xs font-semibold transition-colors cursor-pointer ${
                    filter === f.value
                      ? "bg-black text-white"
                      : "text-neutral-600 hover:text-black"
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>

            <button
              onClick={() => loadData(filter)}
              className="inline-flex items-center gap-1.5 bg-white border border-neutral-300 hover:border-black text-xs font-semibold px-3.5 py-2 rounded-lg transition-colors cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${syncing ? "animate-spin" : ""}`} />
              Sync Live Stream
            </button>
          </div>
        </div>

        {/* Live Transaction Feed Table */}
        <div className="bg-white border border-neutral-200 rounded-2xl overflow-hidden shadow-sm">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-neutral-200 bg-neutral-50 text-[11px] uppercase tracking-wider text-neutral-500">
                  <th className="py-3 px-4 font-semibold">Time</th>
                  <th className="py-3 px-4 font-semibold">Tx ID</th>
                  <th className="py-3 px-4 font-semibold">Source</th>
                  <th className="py-3 px-4 font-semibold">Destination</th>
                  <th className="py-3 px-4 font-semibold">Amount</th>
                  <th className="py-3 px-4 font-semibold">Latency</th>
                  <th className="py-3 px-4 font-semibold">Decision Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100 text-xs">
                {transactions.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-10 text-center text-neutral-400">
                      No transactions match the current filter. Initiate a payment in the
                      Customer Portal to see live switch telemetry.
                    </td>
                  </tr>
                ) : (
                  transactions.map((tx) => (
                    <tr
                      key={tx.tx_id}
                      onClick={() => setSelectedTxId(tx.tx_id)}
                      className={`cursor-pointer transition-colors ${
                        selectedTx?.tx_id === tx.tx_id
                          ? "bg-neutral-100"
                          : "hover:bg-neutral-50"
                      }`}
                    >
                      <td className="py-3 px-4 font-mono text-neutral-500">{tx.timestamp}</td>
                      <td className="py-3 px-4 font-mono font-semibold text-black">{tx.tx_id}</td>
                      <td className="py-3 px-4 text-neutral-700">{tx.source}</td>
                      <td className="py-3 px-4">
                        <div className="font-medium text-neutral-900">{tx.dest_name}</div>
                        <div className="text-[11px] text-neutral-400 font-mono">
                          {tx.destination}
                        </div>
                      </td>
                      <td className="py-3 px-4 font-mono font-semibold">{formatINR(tx.amount)}</td>
                      <td className="py-3 px-4 font-mono">
                        <span className={tx.sla_ok ? "text-emerald-700" : "text-red-600"}>
                          {tx.latency_ms} ms
                        </span>
                      </td>
                      <td className="py-3 px-4">
                        <DecisionBadge decision={tx.decision} riskPct={tx.risk_pct} compact />
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Transaction Inspection Panel */}
        {selectedTx && (
          <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-sm space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-neutral-100 pb-4">
              <div className="flex items-center gap-3 flex-wrap">
                <h2 className="text-base font-bold text-black">Transaction Inspection</h2>
                <select
                  value={selectedTx.tx_id}
                  onChange={(e) => setSelectedTxId(e.target.value)}
                  className="text-xs font-mono border border-neutral-300 rounded-lg px-3 py-1.5 bg-white focus:outline-none focus:border-black"
                >
                  {transactions.map((t) => (
                    <option key={t.tx_id} value={t.tx_id}>
                      {t.tx_id} — {t.dest_name} ({t.decision})
                    </option>
                  ))}
                </select>
                <DecisionBadge decision={selectedTx.decision} riskPct={selectedTx.risk_pct} />
              </div>

              <div className="flex items-center gap-2 flex-wrap">
                <button
                  onClick={() => handleOverride("APPROVE")}
                  className="inline-flex items-center gap-1.5 bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold px-3 py-1.5 rounded-lg cursor-pointer"
                >
                  <CheckCircle className="w-3.5 h-3.5" />
                  Force Approve
                </button>
                <button
                  onClick={() => handleOverride("STEP_UP_MFA")}
                  className="inline-flex items-center gap-1.5 bg-amber-500 hover:bg-amber-600 text-white text-xs font-semibold px-3 py-1.5 rounded-lg cursor-pointer"
                >
                  <AlertTriangle className="w-3.5 h-3.5" />
                  Trigger Re-Auth
                </button>
                <button
                  onClick={() => handleOverride("FLAG_HIGH_RISK")}
                  className="inline-flex items-center gap-1.5 bg-red-600 hover:bg-red-700 text-white text-xs font-semibold px-3 py-1.5 rounded-lg cursor-pointer"
                >
                  <Ban className="w-3.5 h-3.5" />
                  Freeze Account
                </button>
              </div>
            </div>

            {actionMsg && (
              <div className="text-xs font-medium bg-neutral-100 border border-neutral-200 rounded-lg px-3.5 py-2 text-neutral-800">
                {actionMsg}
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-7">
                <h3 className="text-xs font-bold uppercase tracking-wider text-neutral-500 mb-3">
                  SHAP & Policy Feature Attribution
                </h3>
                <ShapChart
                  data={selectedTx.explainability || []}
                  reasons={selectedTx.reasons || []}
                />
              </div>

              <div className="lg:col-span-5 space-y-4">
                <div className="border border-neutral-200 rounded-xl p-4 bg-neutral-50">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-neutral-500 mb-2">
                    Regulatory Audit Reason Codes
                  </h3>
                  <ul className="space-y-1.5 text-xs text-neutral-800">
                    {(selectedTx.reasons || []).map((r, i) => (
                      <li key={i} className="flex items-start gap-2">
                        <span className="w-1.5 h-1.5 rounded-full bg-black mt-1.5 shrink-0" />
                        <span>{r}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="border border-neutral-200 rounded-xl p-4 bg-white">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-neutral-500 mb-2">
                    2-Hop Ego-Graph Telemetry
                  </h3>
                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div>
                      <span className="text-neutral-400 block">Risk Tier</span>
                      <span className="font-mono font-semibold">{selectedTx.risk_tier}</span>
                    </div>
                    <div>
                      <span className="text-neutral-400 block">SLA Compliance</span>
                      <span className="font-mono font-semibold">
                        {selectedTx.sla_ok ? "PASS (< 100 ms)" : "EXCEEDED"}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Syndicate Blacklist Table */}
        <div className="bg-white border border-neutral-200 rounded-2xl overflow-hidden shadow-sm">
          <div className="px-5 py-4 border-b border-neutral-200 flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-red-600" />
            <h2 className="text-sm font-bold text-black">Syndicate Blacklist</h2>
            <span className="text-xs text-neutral-400 ml-auto">{blacklist.length} entries</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-neutral-200 bg-neutral-50 text-[11px] uppercase tracking-wider text-neutral-500">
                  <th className="py-2.5 px-4 font-semibold">Tx ID</th>
                  <th className="py-2.5 px-4 font-semibold">Flagged Destination</th>
                  <th className="py-2.5 px-4 font-semibold">Risk Score</th>
                  <th className="py-2.5 px-4 font-semibold">Timestamp</th>
                  <th className="py-2.5 px-4 font-semibold">Reason</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100">
                {blacklist.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="py-6 text-center text-neutral-400">
                      No accounts blacklisted in this session.
                    </td>
                  </tr>
                ) : (
                  blacklist.map((b, idx) => (
                    <tr key={`${b.tx_id}-${idx}`}>
                      <td className="py-2.5 px-4 font-mono font-semibold">{b.tx_id}</td>
                      <td className="py-2.5 px-4 font-mono">{b.account}</td>
                      <td className="py-2.5 px-4 font-mono text-red-600 font-semibold">
                        {(Number(b.risk_score) * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-4 font-mono text-neutral-500">{b.timestamp}</td>
                      <td className="py-2.5 px-4 text-neutral-700">{b.reason}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </main>

      <Footer />
    </div>
  )
}
