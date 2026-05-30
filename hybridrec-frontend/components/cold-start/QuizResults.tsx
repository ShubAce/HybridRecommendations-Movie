import Link from "next/link";
import RecommendationGrid from "@/components/recommend/RecommendationGrid";
import type { Movie, QuizQuestion } from "@/lib/types";
import { truncate } from "@/lib/utils";

type QuizResultsProps = {
	recommendations: Movie[];
	answers: number[];
	questions: QuizQuestion[];
	fallback: boolean;
	latencyMs: number | null;
	pseudoVectorNorm: number | null;
	onReset: () => void;
};

function formatChoice(answer: number, question: QuizQuestion) {
	if (answer === 0) return question.movie_a.title;
	if (answer === 1) return question.movie_b.title;
	return "No preference";
}

export default function QuizResults({ recommendations, answers, questions, fallback, latencyMs, pseudoVectorNorm, onReset }: QuizResultsProps) {
	return (
		<section className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-12">
			<div className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
				<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Results</p>
				<h1 className="font-display mt-4 text-3xl text-white sm:text-4xl">Your personalized recommendations are ready.</h1>
				<p className="mt-3 text-sm text-slate-300">Based on your preferences, we assembled a fresh mix of titles across the catalog.</p>

				<div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
					{questions.map((question, index) => (
						<div
							key={question.id}
							className="rounded-2xl border border-slate-800/70 bg-slate-950/40 p-3"
						>
							<p className="text-[10px] uppercase tracking-[0.28em] text-slate-500">Q{index + 1}</p>
							<p className="mt-2 text-sm text-slate-200">{truncate(formatChoice(answers[index], question), 38)}</p>
						</div>
					))}
				</div>

				<div className="mt-6 flex flex-wrap gap-3 text-xs uppercase tracking-[0.28em] text-slate-500">
					<span>{latencyMs ? `Generated in ${latencyMs}ms` : "Latency pending"}</span>
					<span>{fallback ? "Fallback used" : "Cold start model"}</span>
					{pseudoVectorNorm ? <span>Vector norm {pseudoVectorNorm.toFixed(2)}</span> : null}
				</div>
			</div>

			<div className="flex flex-col gap-4">
				<h2 className="font-display text-2xl text-white">Recommended for you</h2>
				<RecommendationGrid movies={recommendations} />
			</div>

			<div className="flex flex-wrap gap-3">
				<button
					onClick={onReset}
					type="button"
					className="rounded-full border border-slate-700/70 bg-slate-900/70 px-5 py-2 text-xs font-semibold uppercase tracking-[0.24em] text-slate-100 transition hover:border-slate-500 hover:bg-slate-900/90"
				>
					Retake quiz
				</button>
				<Link
					href="/movies"
					className="rounded-full border border-slate-700/60 px-5 py-2 text-xs font-semibold uppercase tracking-[0.24em] text-slate-200 transition hover:border-slate-500 hover:text-white"
				>
					Browse all movies
				</Link>
			</div>
		</section>
	);
}
