"use client";

import { useEffect, useMemo, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import RecommendationGrid from "@/components/recommend/RecommendationGrid";
import StrategyToggle from "@/components/recommend/StrategyToggle";
import LoadingGrid from "@/components/shared/LoadingGrid";
import { useRecommendations } from "@/hooks/useRecommendations";
import type { Strategy } from "@/lib/types";

const STRATEGY_LABELS: Record<Strategy, string> = {
	hybrid_neural: "Hybrid Neural",
	hybrid_weighted: "Hybrid Weighted",
	cf_only: "CF Only",
	popularity: "Popularity",
};

const DEFAULT_STRATEGY: Strategy = "hybrid_neural";

function toUserId(raw: string | string[] | undefined) {
	if (!raw) return 0;
	const value = Array.isArray(raw) ? raw[0] : raw;
	const parsed = Number.parseInt(value, 10);
	return Number.isNaN(parsed) ? 0 : parsed;
}

export default function RecommendPage() {
	const params = useParams();
	const router = useRouter();
	const userId = useMemo(() => toUserId(params.userId), [params.userId]);
	const [inputId, setInputId] = useState("");
	const [strategy, setStrategy] = useState<Strategy>(DEFAULT_STRATEGY);

	const { data, loading, error, refresh } = useRecommendations({
		userId,
		strategy,
		n: 16,
	});

	useEffect(() => {
		if (userId) setInputId(String(userId));
	}, [userId]);

	const interactions = data?.n_interactions ?? null;
	const strategyLabel = STRATEGY_LABELS[strategy];
	const recommendations = data?.recommendations ?? [];

	return (
		<div className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-12">
			<section className="flex flex-col gap-6 rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
				<div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
					<div>
						<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Recommendations</p>
						<h1 className="font-display mt-3 text-3xl text-white sm:text-4xl">User {userId || "-"}</h1>
						<p className="mt-2 text-sm text-slate-300">
							{interactions === null ? "Interaction count pending" : `${interactions} movies rated`}
						</p>
					</div>
					<div className="flex items-center gap-3 text-sm text-slate-300">
						<span className="text-slate-500">Strategy</span>
						<span className="rounded-full border border-slate-700/70 px-3 py-1 text-xs uppercase tracking-wide text-slate-100">
							{strategyLabel}
						</span>
					</div>
				</div>

				<form
					onSubmit={(event) => {
						event.preventDefault();
						const nextId = Number.parseInt(inputId, 10);
						if (!Number.isNaN(nextId)) {
							router.push(`/recommend/${nextId}`);
						}
					}}
					className="flex flex-col gap-3 rounded-2xl border border-slate-800/70 bg-slate-950/60 p-4 sm:flex-row sm:items-center"
				>
					<label className="text-xs uppercase tracking-[0.3em] text-slate-500">
						Search user id
						<input
							type="number"
							inputMode="numeric"
							min={1}
							value={inputId}
							onChange={(event) => setInputId(event.target.value)}
							className="mt-2 w-full rounded-xl border border-slate-700/60 bg-slate-950/60 px-4 py-2 text-sm text-slate-100 outline-none transition focus:border-slate-500"
							placeholder="42"
						/>
					</label>
					<button
						type="submit"
						className="inline-flex items-center justify-center rounded-full border border-slate-700/70 bg-slate-900/70 px-5 py-2 text-sm font-semibold text-slate-100 transition hover:border-slate-500 hover:bg-slate-900/90"
					>
						Get recommendations
					</button>
				</form>
			</section>

			<section className="flex flex-col gap-4">
				<div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
					<h2 className="font-display text-2xl text-white">Recommendation feed</h2>
					<StrategyToggle
						value={strategy}
						onChange={setStrategy}
					/>
				</div>

				{error ? (
					<div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-sm text-rose-100">
						<p>{error}</p>
						<button
							type="button"
							onClick={refresh}
							className="mt-4 inline-flex items-center justify-center rounded-full border border-rose-400/40 px-4 py-2 text-xs font-semibold uppercase tracking-wide text-rose-100 transition hover:border-rose-300/70"
						>
							Retry
						</button>
					</div>
				) : loading ? (
					<LoadingGrid count={16} />
				) : (
					<RecommendationGrid movies={recommendations} />
				)}
			</section>

			<div className="text-xs uppercase tracking-[0.3em] text-slate-500">
				{data?.latency_ms ? `Generated in ${data.latency_ms}ms` : "Latency pending"} - {data?.strategy ?? strategy}
			</div>
		</div>
	);
}
