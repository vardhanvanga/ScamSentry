const STYLES = {
  CLEARED: {
    bg: "bg-emerald-50 border-emerald-200 text-emerald-800",
    dot: "bg-emerald-500",
    label: "CLEARED",
  },
  WARNED: {
    bg: "bg-amber-50 border-amber-200 text-amber-800",
    dot: "bg-amber-500",
    label: "WARNED",
  },
  STOPPED: {
    bg: "bg-red-50 border-red-200 text-red-800",
    dot: "bg-red-600",
    label: "STOPPED",
  },
}

export default function DecisionBadge({ decision = "CLEARED", riskPct = null, compact = false }) {
  const style = STYLES[decision] || STYLES.CLEARED

  return (
    <span
      className={`inline-flex items-center gap-1.5 border rounded-full font-semibold tracking-wide ${style.bg} ${
        compact ? "px-2 py-0.5 text-[11px]" : "px-3 py-1 text-xs"
      }`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${style.dot}`} />
      <span>{style.label}</span>
      {riskPct !== null && riskPct !== undefined && (
        <span className="opacity-75 font-mono">({Number(riskPct).toFixed(1)}%)</span>
      )}
    </span>
  )
}
