const BASE = "/api/v1"

async function request(path, options = {}) {
  const res = await fetch(BASE + path, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  })
  const data = await res.json()
  if (!res.ok) throw { status: res.status, detail: data.detail || "Request failed" }
  return data
}

export const api = {
  evaluate: (payload) => request("/switch/evaluate", { method: "POST", body: JSON.stringify(payload) }),
  health: () => request("/switch/health"),
  metrics: () => request("/switch/metrics"),
  getAccounts: () => request("/ledger/accounts"),
  getAccount: (id) => request(`/ledger/accounts/${id}`),
  createAccount: (data) => request("/ledger/accounts", { method: "POST", body: JSON.stringify(data) }),
  deleteAccount: (id) => request(`/ledger/accounts/${id}`, { method: "DELETE" }),
  getTransactions: (filter) => request(`/ledger/transactions${filter ? "?filter=" + filter : ""}`),
  transact: (data) => request("/ledger/transact", { method: "POST", body: JSON.stringify(data) }),
  checkBalance: (pin) => request("/ledger/balance", { method: "POST", body: JSON.stringify({ pin }) }),
  getSender: () => request("/ledger/sender"),
  forceAction: (tx_id, action) => request("/ledger/action", { method: "POST", body: JSON.stringify({ tx_id, action }) }),
  getBlacklist: () => request("/ledger/blacklist"),
}
