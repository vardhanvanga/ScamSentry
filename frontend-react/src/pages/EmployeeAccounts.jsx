import { useEffect, useState } from "react"
import { Plus, ChevronDown, ChevronUp, Trash2, FileText } from "lucide-react"
import { api } from "../api/client"
import Navbar from "../components/Navbar"
import EmployeeNav from "../components/EmployeeNav"
import Footer from "../components/Footer"

const CLASSIFICATIONS = [
  "Verified Standard Retail Individual Account",
  "Verified Standard Merchant Account",
  "Flagged Account (Repeated High-Velocity Layering Inquiries)",
  "Flagged Account (Previous Scam Incident Report #AML-2026-089)",
  "Flagged Account (Excessive Fan-In Velocity & Dispersal Signals)",
]

export default function EmployeeAccounts() {
  const [accounts, setAccounts] = useState([])
  const [selectedId, setSelectedId] = useState("")
  const [accountDetail, setAccountDetail] = useState(null)
  const [showCreate, setShowCreate] = useState(false)

  // New account form
  const [name, setName] = useState("")
  const [phone, setPhone] = useState("")
  const [upi, setUpi] = useState("")
  const [bank, setBank] = useState("HDFC Premier Banking")
  const [accountNum, setAccountNum] = useState("")
  const [accType, setAccType] = useState(CLASSIFICATIONS[0])
  const [creating, setCreating] = useState(false)

  const loadAccounts = async (selectFirst = false) => {
    try {
      const list = await api.getAccounts()
      setAccounts(list)
      if ((selectFirst || !selectedId) && list.length > 0) {
        setSelectedId(list[0].id)
      }
    } catch (err) {
      console.error("Failed to fetch accounts", err)
    }
  }

  useEffect(() => {
    loadAccounts(true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (!selectedId) return
    api
      .getAccount(selectedId)
      .then(setAccountDetail)
      .catch((err) => console.error("Failed to fetch account detail", err))
  }, [selectedId])

  const handleCreate = async (e) => {
    e.preventDefault()
    if (!name.trim() || !phone.trim()) return
    setCreating(true)
    try {
      const res = await api.createAccount({
        name: name.trim(),
        phone: phone.trim(),
        upi: upi.trim() || undefined,
        bank: bank.trim() || undefined,
        account_num: accountNum.trim() || undefined,
        type: accType,
      })
      setName("")
      setPhone("")
      setUpi("")
      setAccountNum("")
      setShowCreate(false)
      await loadAccounts()
      if (res?.account?.id) setSelectedId(res.account.id)
    } catch (err) {
      console.error("Create account failed", err)
    } finally {
      setCreating(false)
    }
  }

  const handleDelete = async (id) => {
    try {
      await api.deleteAccount(id)
      const remaining = accounts.filter((a) => a.id !== id)
      setAccounts(remaining)
      if (selectedId === id) {
        setSelectedId(remaining[0]?.id || "")
        if (remaining.length === 0) setAccountDetail(null)
      }
    } catch (err) {
      console.error("Delete account failed", err)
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
      <Navbar subtitle="Account Registry & Compliance Statements" />
      <EmployeeNav />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold text-black">Accounts & Bank Statements</h1>
            <p className="text-xs text-neutral-500 mt-0.5">
              Manage KYC profiles, regulatory risk classifications, and inspect account ledgers
            </p>
          </div>
          <button
            onClick={() => setShowCreate((v) => !v)}
            className="inline-flex items-center gap-1.5 bg-black text-white text-xs font-semibold px-4 py-2 rounded-lg hover:bg-neutral-800 transition-colors cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            Register New Account
            {showCreate ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        {/* Expandable Register New Account Form */}
        {showCreate && (
          <form
            onSubmit={handleCreate}
            className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-sm space-y-4"
          >
            <h2 className="text-sm font-bold text-black">Register New Ledger Account</h2>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div>
                <label className="block text-xs font-semibold text-neutral-700 mb-1">
                  Account Holder Name *
                </label>
                <input
                  type="text"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g. Rohan Verma"
                  className="w-full px-3 py-2 text-xs border border-neutral-300 rounded-lg focus:outline-none focus:border-black"
                  required
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-neutral-700 mb-1">
                  Phone Number *
                </label>
                <input
                  type="text"
                  value={phone}
                  onChange={(e) => setPhone(e.target.value)}
                  placeholder="e.g. 9876501234"
                  className="w-full px-3 py-2 text-xs border border-neutral-300 rounded-lg focus:outline-none focus:border-black font-mono"
                  required
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-neutral-700 mb-1">
                  UPI Handle (Optional)
                </label>
                <input
                  type="text"
                  value={upi}
                  onChange={(e) => setUpi(e.target.value)}
                  placeholder="auto-generated if blank"
                  className="w-full px-3 py-2 text-xs border border-neutral-300 rounded-lg focus:outline-none focus:border-black font-mono"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-neutral-700 mb-1">
                  Bank Name & IFSC
                </label>
                <input
                  type="text"
                  value={bank}
                  onChange={(e) => setBank(e.target.value)}
                  className="w-full px-3 py-2 text-xs border border-neutral-300 rounded-lg focus:outline-none focus:border-black"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-neutral-700 mb-1">
                  Account Number (Optional)
                </label>
                <input
                  type="text"
                  value={accountNum}
                  onChange={(e) => setAccountNum(e.target.value)}
                  placeholder="auto-generated if blank"
                  className="w-full px-3 py-2 text-xs border border-neutral-300 rounded-lg focus:outline-none focus:border-black font-mono"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-neutral-700 mb-1">
                  Regulatory Classification
                </label>
                <select
                  value={accType}
                  onChange={(e) => setAccType(e.target.value)}
                  className="w-full px-3 py-2 text-xs border border-neutral-300 rounded-lg bg-white focus:outline-none focus:border-black"
                >
                  {CLASSIFICATIONS.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowCreate(false)}
                className="px-4 py-2 text-xs font-semibold border border-neutral-300 rounded-lg hover:bg-neutral-100 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={creating}
                className="px-5 py-2 text-xs font-semibold bg-black text-white rounded-lg hover:bg-neutral-800 cursor-pointer"
              >
                {creating ? "Creating..." : "Create Account"}
              </button>
            </div>
          </form>
        )}

        {/* Accounts Overview Table */}
        <div className="bg-white border border-neutral-200 rounded-2xl overflow-hidden shadow-sm">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-neutral-200 bg-neutral-50 text-[11px] uppercase tracking-wider text-neutral-500">
                  <th className="py-3 px-4 font-semibold">ID</th>
                  <th className="py-3 px-4 font-semibold">Account Holder</th>
                  <th className="py-3 px-4 font-semibold">UPI / Phone</th>
                  <th className="py-3 px-4 font-semibold">Balance</th>
                  <th className="py-3 px-4 font-semibold">Regulatory Status</th>
                  <th className="py-3 px-4 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100">
                {accounts.map((acc) => {
                  const isFlagged = acc.regulatory_status?.toLowerCase().includes("flag")
                  return (
                    <tr
                      key={acc.id}
                      onClick={() => setSelectedId(acc.id)}
                      className={`cursor-pointer transition-colors ${
                        selectedId === acc.id ? "bg-neutral-100" : "hover:bg-neutral-50"
                      }`}
                    >
                      <td className="py-3 px-4 font-mono font-semibold">{acc.id}</td>
                      <td className="py-3 px-4">
                        <div className="font-semibold text-black">{acc.name}</div>
                        <div className="text-[11px] text-neutral-400">{acc.bank}</div>
                      </td>
                      <td className="py-3 px-4 font-mono">
                        <div>{acc.upi}</div>
                        <div className="text-[11px] text-neutral-400">{acc.phone}</div>
                      </td>
                      <td className="py-3 px-4 font-mono font-semibold">
                        {formatINR(acc.balance)}
                      </td>
                      <td className="py-3 px-4">
                        <span
                          className={`inline-flex px-2.5 py-1 rounded-md text-[11px] font-semibold border leading-tight ${
                            isFlagged
                              ? "bg-red-50 border-red-200 text-red-700"
                              : "bg-emerald-50 border-emerald-200 text-emerald-700"
                          }`}
                        >
                          {acc.regulatory_status}
                        </span>
                      </td>
                      <td className="py-3 px-4 text-right">
                        <button
                          onClick={(e) => {
                            e.stopPropagation()
                            handleDelete(acc.id)
                          }}
                          title="Delete account"
                          className="p-1.5 text-neutral-400 hover:text-red-600 rounded-md hover:bg-red-50 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Formal Bank Statement Viewer */}
        {accountDetail && (
          <div className="bg-white border border-neutral-200 rounded-2xl p-6 shadow-sm space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-neutral-100 pb-4">
              <div className="flex items-center gap-2.5">
                <FileText className="w-5 h-5 text-black" />
                <div>
                  <h2 className="text-base font-bold text-black">
                    Official Ledger Statement — {accountDetail.name}
                  </h2>
                  <p className="text-xs text-neutral-500">
                    {accountDetail.bank} • A/C{" "}
                    <span className="font-mono">{accountDetail.account_num}</span> •{" "}
                    {accountDetail.kyc_status}
                  </p>
                </div>
              </div>

              <select
                value={selectedId}
                onChange={(e) => setSelectedId(e.target.value)}
                className="text-xs border border-neutral-300 rounded-lg px-3 py-1.5 bg-white focus:outline-none focus:border-black"
              >
                {accounts.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.id} — {a.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 bg-neutral-50 text-[11px] uppercase tracking-wider text-neutral-500">
                    <th className="py-2.5 px-4 font-semibold">Date & Time</th>
                    <th className="py-2.5 px-4 font-semibold">Reference</th>
                    <th className="py-2.5 px-4 font-semibold">Description</th>
                    <th className="py-2.5 px-4 font-semibold">Type</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Amount</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Closing Balance</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100">
                  {(accountDetail.statement || []).map((row, i) => (
                    <tr key={i}>
                      <td className="py-2.5 px-4 font-mono text-neutral-500">{row.date}</td>
                      <td className="py-2.5 px-4 font-mono font-semibold">{row.ref}</td>
                      <td className="py-2.5 px-4 text-neutral-800">{row.desc}</td>
                      <td className="py-2.5 px-4">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                            row.cr_dr === "CR"
                              ? "bg-emerald-50 text-emerald-700"
                              : "bg-red-50 text-red-700"
                          }`}
                        >
                          {row.cr_dr}
                        </span>
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono font-semibold">
                        {formatINR(row.amount)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono">
                        {formatINR(row.closing)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>

      <Footer />
    </div>
  )
}
