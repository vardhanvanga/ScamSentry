import { useEffect, useState } from "react"
import { Cpu, Zap, GitBranch, Layers } from "lucide-react"
import { api } from "../api/client"
import Navbar from "../components/Navbar"
import EmployeeNav from "../components/EmployeeNav"
import Footer from "../components/Footer"

const TOPOLOGIES = [
  {
    pattern: "Single-Hop Baseline",
    description: "Routine P2P or merchant checkout with normal ego-graph degree",
    riskTier: "LOW_RISK (< 0.40)",
    action: "APPROVE (CLEARED)",
  },
  {
    pattern: "Multi-Hop Mule Layering",
    description: "Layered peel-chain transfers across 2+ intermediate shell nodes",
    riskTier: "HIGH_RISK (≥ 0.85)",
    action: "FLAG_HIGH_RISK (STOPPED)",
  },
  {
    pattern: "Circular Wash Smurfing",
    description: "Closed-loop settlement cycles structured below reporting limits",
    riskTier: "HIGH_RISK (≥ 0.85)",
    action: "FLAG_HIGH_RISK (STOPPED)",
  },
  {
    pattern: "Rapid Fan-Out Aggregation",
    description: "Disproportionate fan-in/fan-out burst within narrow time window",
    riskTier: "MEDIUM / HIGH RISK",
    action: "STEP_UP_MFA / FLAG",
  },
]

export default function EmployeeAbout() {
  const [health, setHealth] = useState(null)
  const [metrics, setMetrics] = useState(null)

  useEffect(() => {
    Promise.all([api.health().catch(() => null), api.metrics().catch(() => null)]).then(
      ([h, m]) => {
        setHealth(h)
        setMetrics(m)
      }
    )
  }, [])

  return (
    <div className="min-h-screen flex flex-col bg-neutral-50 text-neutral-900">
      <Navbar subtitle="Architecture & System Specifications" />
      <EmployeeNav />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8 space-y-6">
        <div>
          <h1 className="text-xl font-bold text-black">
            STAR-Fraud Engine — Architecture & Benchmarks
          </h1>
          <p className="text-xs text-neutral-500 mt-0.5">
            Graph Temporal Transformer + Hybrid XGBoost + SHAP Explainability Gateway
          </p>
        </div>

        {/* 5-Column Metrics Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
          <div className="bg-white border border-neutral-200 rounded-xl p-4">
            <p className="text-[11px] uppercase tracking-wider text-neutral-400 font-semibold">
              Switch Latency SLA
            </p>
            <p className="text-xl font-bold text-black mt-1 font-mono">&lt; 100 ms</p>
            <p className="text-[11px] text-emerald-600 mt-0.5 font-medium">
              {metrics?.latency_p95_ms ? `Live p95: ${metrics.latency_p95_ms} ms` : "Sub-100ms target"}
            </p>
          </div>
          <div className="bg-white border border-neutral-200 rounded-xl p-4">
            <p className="text-[11px] uppercase tracking-wider text-neutral-400 font-semibold">
              PR-AUC (Illicit)
            </p>
            <p className="text-xl font-bold text-black mt-1 font-mono">0.914</p>
            <p className="text-[11px] text-neutral-500 mt-0.5">Temporal test split</p>
          </div>
          <div className="bg-white border border-neutral-200 rounded-xl p-4">
            <p className="text-[11px] uppercase tracking-wider text-neutral-400 font-semibold">
              F1-Score
            </p>
            <p className="text-xl font-bold text-black mt-1 font-mono">0.862</p>
            <p className="text-[11px] text-neutral-500 mt-0.5">Hybrid GTT + XGB</p>
          </div>
          <div className="bg-white border border-neutral-200 rounded-xl p-4">
            <p className="text-[11px] uppercase tracking-wider text-neutral-400 font-semibold">
              Graph Size
            </p>
            <p className="text-xl font-bold text-black mt-1 font-mono">
              {health?.graph_nodes ? health.graph_nodes.toLocaleString() : "203,769"}
            </p>
            <p className="text-[11px] text-neutral-500 mt-0.5">
              {health?.graph_edges ? `${health.graph_edges.toLocaleString()} edges` : "234,355 edges"}
            </p>
          </div>
          <div className="bg-white border border-neutral-200 rounded-xl p-4">
            <p className="text-[11px] uppercase tracking-wider text-neutral-400 font-semibold">
              Class Imbalance
            </p>
            <p className="text-xl font-bold text-black mt-1 font-mono">~9.8%</p>
            <p className="text-[11px] text-neutral-500 mt-0.5">
              Device: {health?.torch_device || "CPU"}
            </p>
          </div>
        </div>

        {/* Two-Column Specifications & Topology Table */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left: Working Specifications */}
          <div className="lg:col-span-6 bg-white border border-neutral-200 rounded-2xl p-6 space-y-5">
            <div className="flex items-center gap-2 border-b border-neutral-100 pb-3">
              <Cpu className="w-4 h-4 text-black" />
              <h2 className="text-sm font-bold text-black">Working Specifications</h2>
            </div>

            <div className="space-y-4 text-xs text-neutral-700">
              <div className="flex items-start gap-3">
                <Zap className="w-4 h-4 text-neutral-400 shrink-0 mt-0.5" />
                <div>
                  <p className="font-bold text-black">Latency Percentiles & SLA Gate</p>
                  <p className="text-neutral-500 mt-0.5 leading-relaxed">
                    2-hop ego-graph extraction + GTT forward pass + XGBoost fusion executes
                    in 60–85 ms on CPU, enforced by CI/CD regression gates (&lt; 100.0 ms p95).
                  </p>
                </div>
              </div>

              <div className="flex items-start gap-3">
                <GitBranch className="w-4 h-4 text-neutral-400 shrink-0 mt-0.5" />
                <div>
                  <p className="font-bold text-black">2-Hop Ego-Graph Sampling</p>
                  <p className="text-neutral-500 mt-0.5 leading-relaxed">
                    Extracts localized k-hop neighborhoods around the target transaction node
                    using PyTorch Geometric, avoiding full-graph message passing overhead.
                  </p>
                </div>
              </div>

              <div className="flex items-start gap-3">
                <Layers className="w-4 h-4 text-neutral-400 shrink-0 mt-0.5" />
                <div>
                  <p className="font-bold text-black">GTT Encoder + Hybrid XGBoost Fusion</p>
                  <p className="text-neutral-500 mt-0.5 leading-relaxed">
                    Produces 32-dimensional structural embeddings (dims 165–196) concatenated
                    with 165 tabular transaction features (dims 0–164) for gradient-boosted
                    scoring and TreeSHAP attribution.
                  </p>
                </div>
              </div>
            </div>
          </div>

          {/* Right: Attack Topology Table */}
          <div className="lg:col-span-6 bg-white border border-neutral-200 rounded-2xl p-6 space-y-4">
            <h2 className="text-sm font-bold text-black border-b border-neutral-100 pb-3">
              Supported Fraud Attack Topologies
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 text-[11px] uppercase tracking-wider text-neutral-500">
                    <th className="py-2 pr-3 font-semibold">Topology</th>
                    <th className="py-2 pr-3 font-semibold">Behavior</th>
                    <th className="py-2 font-semibold">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100">
                  {TOPOLOGIES.map((t) => (
                    <tr key={t.pattern}>
                      <td className="py-2.5 pr-3 font-semibold text-black">{t.pattern}</td>
                      <td className="py-2.5 pr-3 text-neutral-600">{t.description}</td>
                      <td className="py-2.5 font-mono text-[11px] font-semibold text-neutral-800">
                        {t.action}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Inference Flow Description */}
        <div className="bg-white border border-neutral-200 rounded-2xl p-6">
          <h2 className="text-sm font-bold text-black mb-2">End-to-End Inference Flow</h2>
          <p className="text-xs text-neutral-600 leading-relaxed">
            Incoming UPI / payment-switch payloads arrive at the FastAPI Gateway, which triggers
            2-hop ego-graph extraction around the target account node, runs the Graph Temporal
            Transformer to encode structural money-mule topology, fuses the embedding with
            velocity and structuring features in XGBoost, maps top TreeSHAP attributions to
            RBI FREE-AI banking reason codes via <span className="font-mono">DomainFeatureMapper</span>,
            and logs flagged/step-up decisions to the immutable JSONL regulatory audit trail.
          </p>
        </div>
      </main>

      <Footer />
    </div>
  )
}
