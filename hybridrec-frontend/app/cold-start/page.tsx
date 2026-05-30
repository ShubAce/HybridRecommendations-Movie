"use client";

import Link from "next/link";
import PreferenceQuiz from "@/components/cold-start/PreferenceQuiz";
import QuizResults from "@/components/cold-start/QuizResults";
import LoadingGrid from "@/components/shared/LoadingGrid";
import { useColdStart } from "@/hooks/useColdStart";

function QuestionSkeleton() {
	return (
		<div className="grid gap-6 lg:grid-cols-2">
			{Array.from({ length: 2 }).map((_, index) => (
				<div
					key={index}
					className="h-56 animate-pulse rounded-2xl border border-slate-800/70 bg-slate-900/60"
				/>
			))}
		</div>
	);
}

export default function ColdStartPage() {
	const { state, chooseAnswer, skip, back, reset } = useColdStart();

	if (state.step === "error") {
		return (
			<section className="mx-auto flex w-full max-w-5xl flex-col gap-6 px-6 py-16">
				<div className="rounded-3xl border border-rose-500/30 bg-rose-500/10 p-6 text-rose-100">
					<p className="text-xs uppercase tracking-[0.38em] text-rose-200">Cold start</p>
					<h1 className="font-display mt-3 text-2xl text-white">Unable to load the quiz.</h1>
					<p className="mt-3 text-sm text-rose-100/80">{state.message}</p>
					<button
						onClick={reset}
						type="button"
						className="mt-6 rounded-full border border-rose-400/40 px-4 py-2 text-xs font-semibold uppercase tracking-[0.24em] text-rose-100 transition hover:border-rose-300/70"
					>
						Retry quiz
					</button>
				</div>
			</section>
		);
	}

	if (state.step === "loading") {
		return (
			<section className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-16">
				<div className="flex flex-col gap-4">
					<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Cold start</p>
					<h1 className="font-display text-3xl text-white sm:text-4xl">Loading your quiz...</h1>
					<p className="text-sm text-slate-400">Preparing 5 preference matchups.</p>
				</div>
				<div className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
					<QuestionSkeleton />
				</div>
			</section>
		);
	}

	if (state.step === "fetching") {
		return (
			<section className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-16">
				<div className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
					<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Generating</p>
					<h1 className="font-display mt-3 text-3xl text-white sm:text-4xl">Calculating your recommendations.</h1>
					<p className="mt-3 text-sm text-slate-300">Aligning your answers with the content embedding space.</p>
					<div className="mt-6 h-1.5 rounded-full bg-slate-800">
						<div className="h-full w-3/5 animate-pulse rounded-full bg-linear-to-r from-sky-300 via-amber-300 to-emerald-300" />
					</div>
				</div>
				<LoadingGrid count={12} />
			</section>
		);
	}

	if (state.step === "results") {
		return (
			<QuizResults
				recommendations={state.recommendations}
				answers={state.answers}
				questions={state.questions}
				fallback={state.fallback}
				latencyMs={state.latencyMs}
				pseudoVectorNorm={state.pseudoVectorNorm}
				onReset={reset}
			/>
		);
	}

	const question = state.questions[state.questionIndex];
	const touched = state.touched[state.questionIndex];
	const selectedValue = touched ? state.answers[state.questionIndex] : null;

	return (
		<section className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-12">
			<div className="flex flex-col gap-4">
				<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Cold start</p>
				<h1 className="font-display text-3xl text-white sm:text-4xl">New here? Let's map your taste.</h1>
				<p className="text-sm text-slate-300">Answer five quick matchups to generate a personalized starter profile.</p>
				<div className="flex flex-wrap gap-3 text-xs uppercase tracking-[0.28em] text-slate-500">
					<span>5 questions</span>
					<span>Zero ratings required</span>
					<Link
						className="text-slate-300 transition hover:text-white"
						href="/movies"
					>
						Explore catalog
					</Link>
				</div>
			</div>

			<PreferenceQuiz
				question={question}
				questionIndex={state.questionIndex}
				total={state.questions.length}
				selectedValue={selectedValue}
				onChoose={chooseAnswer}
				onSkip={skip}
				onBack={back}
			/>
		</section>
	);
}
