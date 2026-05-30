"use client";

import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "@/lib/api";
import type { MetricsResponse } from "@/lib/types";

const METRIC_KEYS = ["ndcg@5", "ndcg@10", "ndcg@20"] as const;
const TABLE_METRICS = [
	{ key: "ndcg@10", label: "NDCG@10" },
	{ key: "precision@10", label: "Prec@10" },
	{ key: "recall@10", label: "Rec@10" },
	{ key: "coverage@10", label: "Coverage" },
] as const;

const MODEL_LABELS: Record<string, string> = {
	hybrid_neural: "Hybrid Neural",
	hybrid_weighted: "Hybrid Weighted",
	svd: "SVD",
	cf_only: "CF Only",
	als: "ALS",
	popularity: "Popularity",
	cold_start: "Cold Start",
};

const MODEL_COLORS = ["#8b5cf6", "#10b981", "#f59e0b", "#f43f5e", "#38bdf8"];
const MODEL_ORDER = ["hybrid_neural", "hybrid_weighted", "svd", "cf_only", "als", "popularity", "cold_start"];

function formatModelName(name: string) {
	return MODEL_LABELS[name] ?? name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function formatMetricValue(key: string, value: number | undefined) {
	if (value === undefined || Number.isNaN(value)) return "-";
	if (key.startsWith("coverage")) {
		return `${(value * 100).toFixed(2)}%`;
	}
	return value.toFixed(4);
}

function findMaxValue(rows: Array<{ metrics: Record<string, number> }>, key: string) {
	return rows.reduce((max, row) => Math.max(max, row.metrics[key] ?? 0), 0);
}

export default function ComparePage() {
	const [data, setData] = useState<MetricsResponse | null>(null);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);

	useEffect(() => {
		let active = true;
		setLoading(true);
		setError(null);

		api.metrics()
			.then((response) => {
				if (!active) return;
				setData(response);
			})
			.catch((err: Error) => {
				if (!active) return;
				setError(err.message || "Unable to load metrics.");
			})
			.finally(() => {
				if (!active) return;
				setLoading(false);
			});

		return () => {
			active = false;
		};
	}, []);

	const models = data?.models ?? null;
	const modelIds = useMemo(() => {
		if (!models) return [];
		const ids = Object.keys(models);
		return ids.sort((a, b) => {
			const aIndex = MODEL_ORDER.indexOf(a);
			const bIndex = MODEL_ORDER.indexOf(b);
			const safeA = aIndex === -1 ? MODEL_ORDER.length : aIndex;
			const safeB = bIndex === -1 ? MODEL_ORDER.length : bIndex;
			if (safeA !== safeB) return safeA - safeB;
			return a.localeCompare(b);
		});
	}, [models]);

	const chartData = useMemo(() => {
		if (!models) return [];
		return METRIC_KEYS.map((key) => {
			const row: Record<string, string | number> = { metric: key.toUpperCase() };
			modelIds.forEach((id) => {
				row[id] = models[id]?.[key] ?? 0;
			});
			return row;
		});
	}, [models, modelIds]);

	const tableRows = useMemo(() => {
		if (!models) return [];
		return modelIds.map((id) => ({
			id,
			label: formatModelName(id),
			metrics: models[id] ?? {},
		}));
	}, [models, modelIds]);

	const maxByMetric = useMemo(() => {
		return TABLE_METRICS.reduce<Record<string, number>>((acc, metric) => {
			acc[metric.key] = findMaxValue(tableRows, metric.key);
			return acc;
		}, {});
	}, [tableRows]);

	const highlights = useMemo(() => {
		if (!tableRows.length) return [] as string[];

		const getTop = (metricKey: string, label: string) => {
			let bestId = tableRows[0]?.id ?? "";
			let bestValue = 0;
			for (const row of tableRows) {
				const value = row.metrics[metricKey] ?? 0;
				if (value > bestValue) {
					bestValue = value;
					bestId = row.id;
				}
			}
			if (bestValue === 0) return null;
			return `${label}: ${formatModelName(bestId)} (${bestValue.toFixed(4)})`;
		};

		const items = [
			getTop("ndcg@10", "Top NDCG@10"),
			getTop("precision@10", "Top Precision@10"),
			getTop("recall@10", "Top Recall@10"),
			getTop("coverage@10", "Top Coverage@10"),
		].filter((item): item is string => Boolean(item));

		return items.slice(0, 4);
	}, [tableRows]);

	const note = data?.note ?? null;
	const apiError = data?.error ?? null;

	return (
		<section className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-12">
			<div className="flex flex-col gap-4">
				<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Model comparison</p>
				<h1 className="font-display text-3xl text-white sm:text-4xl">Model performance dashboard</h1>
				<p className="text-sm text-slate-300">Live evaluation metrics from the offline test set.</p>
			</div>

			{error || apiError ? (
				<div className="rounded-3xl border border-rose-500/30 bg-rose-500/10 p-6 text-rose-100">
					<p className="text-xs uppercase tracking-[0.38em] text-rose-200">Metrics</p>
					<h2 className="font-display mt-3 text-2xl text-white">Unable to load metrics.</h2>
					<p className="mt-3 text-sm text-rose-100/80">{error ?? apiError}</p>
				</div>
			) : null}

			{note ? (
				<div className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 text-sm text-slate-300">
					<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Metrics note</p>
					<p className="mt-3">{note}</p>
				</div>
			) : null}

			{loading ? (
				<div className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
					<div className="h-6 w-40 animate-pulse rounded-full bg-slate-800" />
					<div className="mt-6 h-64 w-full animate-pulse rounded-2xl bg-slate-800" />
				</div>
			) : !models || tableRows.length === 0 ? (
				<div className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 text-sm text-slate-300">
					No metrics available yet. Run the evaluation pipeline to populate results.
				</div>
			) : (
				<>
					<section className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
						<div className="flex flex-col gap-2">
							<p className="text-xs uppercase tracking-[0.38em] text-slate-400">NDCG comparison</p>
							<h2 className="font-display text-2xl text-white">Top-K ranking quality</h2>
						</div>
						<div className="mt-6 h-80">
							<ResponsiveContainer
								width="100%"
								height="100%"
							>
								<BarChart
									data={chartData}
									margin={{ left: 8, right: 16 }}
								>
									<CartesianGrid
										strokeDasharray="4 4"
										stroke="#1f2937"
									/>
									<XAxis
										dataKey="metric"
										tick={{ fill: "#cbd5f5", fontSize: 12 }}
									/>
									<YAxis
										tick={{ fill: "#cbd5f5", fontSize: 12 }}
										tickFormatter={(value: number) => value.toFixed(2)}
									/>
									<Tooltip
										formatter={(value: number) => value.toFixed(4)}
										contentStyle={{
											background: "#0f172a",
											borderRadius: "12px",
											border: "1px solid #1f2937",
											color: "#e2e8f0",
										}}
									/>
									<Legend wrapperStyle={{ color: "#cbd5f5" }} />
									{modelIds.map((id, index) => (
										<Bar
											key={id}
											dataKey={id}
											name={formatModelName(id)}
											fill={MODEL_COLORS[index % MODEL_COLORS.length]}
											radius={[8, 8, 0, 0]}
											barSize={26}
										/>
									))}
								</BarChart>
							</ResponsiveContainer>
						</div>
					</section>

					<section className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
						<div className="flex flex-col gap-2">
							<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Full metrics</p>
							<h2 className="font-display text-2xl text-white">Model scorecard</h2>
						</div>
						<div className="mt-6 overflow-x-auto">
							<table className="w-full border-collapse text-left text-sm">
								<thead className="text-xs uppercase tracking-[0.24em] text-slate-400">
									<tr>
										<th className="pb-3 pr-4">Model</th>
										{TABLE_METRICS.map((metric) => (
											<th
												key={metric.key}
												className="pb-3 pr-4"
											>
												{metric.label}
											</th>
										))}
									</tr>
								</thead>
								<tbody>
									{tableRows.map((row) => (
										<tr
											key={row.id}
											className="border-t border-slate-800/70 text-slate-200"
										>
											<td className="py-3 pr-4 font-medium text-white">{row.label}</td>
											{TABLE_METRICS.map((metric) => {
												const value = row.metrics[metric.key];
												const maxValue = maxByMetric[metric.key];
												const isBest = maxValue > 0 && value !== undefined && Math.abs(value - maxValue) < 1e-6;
												return (
													<td
														key={`${row.id}-${metric.key}`}
														className={`py-3 pr-4 ${isBest ? "text-emerald-200" : "text-slate-300"}`}
													>
														{formatMetricValue(metric.key, value)}
														{isBest ? (
															<span className="ml-2 rounded-full border border-emerald-400/40 px-2 py-0.5 text-[10px] uppercase tracking-[0.18em] text-emerald-200">
																Best
															</span>
														) : null}
													</td>
												);
											})}
										</tr>
									))}
								</tbody>
							</table>
						</div>
					</section>

					<section className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
						<div className="flex flex-col gap-2">
							<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Key findings</p>
							<h2 className="font-display text-2xl text-white">Highlights</h2>
						</div>
						{highlights.length ? (
							<ul className="mt-5 space-y-3 text-sm text-slate-300">
								{highlights.map((item) => (
									<li
										key={item}
										className="rounded-2xl border border-slate-800/70 bg-slate-950/40 px-4 py-3"
									>
										{item}
									</li>
								))}
							</ul>
						) : (
							<p className="mt-4 text-sm text-slate-400">Metrics will appear after the evaluation job completes.</p>
						)}
					</section>
				</>
			)}
		</section>
	);
}
