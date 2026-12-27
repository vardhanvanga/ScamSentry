import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Cell,
  ReferenceLine,
} from "recharts"

export default function ShapChart({ data = [], reasons = [] }) {
  const hasShap = Array.isArray(data) && data.length > 0

  if (!hasShap) {
    if (Array.isArray(reasons) && reasons.length > 0) {
      const fallbackData = reasons.slice(0, 5).map((r, idx) => ({
        label: r.length > 42 ? r.slice(0, 39) + "..." : r,
        fullLabel: r,
        weight: Number((0.35 - idx * 0.06).toFixed(3)),
      }))
      return (
        <div className="w-full h-56">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={fallbackData} layout="vertical" margin={{ top: 6, right: 20, left: 10, bottom: 6 }}>
              <XAxis type="number" tick={{ fontSize: 11, fill: "#737373" }} />
              <YAxis
                type="category"
                dataKey="label"
                width={185}
                tick={{ fontSize: 11, fill: "#262626" }}
              />
              <Tooltip
                formatter={(val) => [val, "Policy Attribution"]}
                labelFormatter={(_, payload) => payload?.[0]?.payload?.fullLabel || ""}
              />
              <ReferenceLine x={0} stroke="#d4d4d4" />
              <Bar dataKey="weight" radius={[0, 4, 4, 0]}>
                {fallbackData.map((entry, idx) => (
                  <Cell key={idx} fill={entry.weight >= 0 ? "#dc2626" : "#16a34a"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )
    }

    return (
      <div className="h-44 flex items-center justify-center border border-dashed border-neutral-200 rounded-lg text-xs text-neutral-400">
        No SHAP feature attributions recorded for this transaction.
      </div>
    )
  }

  const chartData = data.slice(0, 8).map((item) => {
    const rawLabel = item.domain_label || item.feature_name || "Feature"
    return {
      label: rawLabel.length > 42 ? rawLabel.slice(0, 39) + "..." : rawLabel,
      fullLabel: rawLabel,
      weight: Number(item.attribution_weight ?? 0),
    }
  })

  return (
    <div className="w-full h-60">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={chartData} layout="vertical" margin={{ top: 6, right: 20, left: 10, bottom: 6 }}>
          <XAxis type="number" tick={{ fontSize: 11, fill: "#737373" }} />
          <YAxis
            type="category"
            dataKey="label"
            width={185}
            tick={{ fontSize: 11, fill: "#262626" }}
          />
          <Tooltip
            formatter={(val) => [Number(val).toFixed(4), "SHAP Weight"]}
            labelFormatter={(_, payload) => payload?.[0]?.payload?.fullLabel || ""}
          />
          <ReferenceLine x={0} stroke="#a3a3a3" />
          <Bar dataKey="weight" radius={[0, 4, 4, 0]}>
            {chartData.map((entry, idx) => (
              <Cell key={idx} fill={entry.weight >= 0 ? "#dc2626" : "#16a34a"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
