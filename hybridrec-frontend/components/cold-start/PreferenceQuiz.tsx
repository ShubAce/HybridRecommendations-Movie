import type { QuizQuestion } from "@/lib/types";
import MoviePairCard from "@/components/cold-start/MoviePairCard";

const ANSWER_MAP = {
	A: 0,
	B: 1,
	NEUTRAL: 0.5,
} as const;

type PreferenceQuizProps = {
	question: QuizQuestion;
	questionIndex: number;
	total: number;
	selectedValue: number | null;
	onChoose: (value: number) => void;
	onSkip: () => void;
	onBack: () => void;
};

export default function PreferenceQuiz({ question, questionIndex, total, selectedValue, onChoose, onSkip, onBack }: PreferenceQuizProps) {
	const progress = Math.round(((questionIndex + 1) / total) * 100);

	return (
		<section className="rounded-3xl border border-slate-800/70 bg-slate-900/60 p-6 shadow-glow">
			<div className="flex flex-wrap items-center justify-between gap-4">
				<p className="text-xs uppercase tracking-[0.38em] text-slate-400">
					Step {questionIndex + 1} of {total}
				</p>
				<p className="text-xs uppercase tracking-[0.28em] text-slate-500">{progress}% complete</p>
			</div>

			<div className="mt-4 h-1.5 rounded-full bg-slate-800">
				<div
					className="h-full rounded-full bg-linear-to-r from-sky-300 via-amber-300 to-emerald-300 transition-[width] duration-500"
					style={{ width: `${progress}%` }}
				/>
			</div>

			<div className="mt-6">
				<h2 className="font-display text-2xl text-white">Which would you rather watch?</h2>
				<p className="mt-2 text-sm text-slate-400">Dimension: {question.dimension}</p>
			</div>

			<div className="mt-8 grid gap-6 lg:grid-cols-2 animate-slide-in">
				<MoviePairCard
					label="A"
					title={question.movie_a.title}
					genres={question.movie_a.genres}
					selected={selectedValue === ANSWER_MAP.A}
					onChoose={() => onChoose(ANSWER_MAP.A)}
				/>
				<MoviePairCard
					label="B"
					title={question.movie_b.title}
					genres={question.movie_b.genres}
					selected={selectedValue === ANSWER_MAP.B}
					onChoose={() => onChoose(ANSWER_MAP.B)}
				/>
			</div>

			<div className="mt-6 flex justify-center">
				<button
					onClick={() => onChoose(ANSWER_MAP.NEUTRAL)}
					type="button"
					className={`rounded-full border px-4 py-2 text-xs font-semibold uppercase tracking-[0.24em] transition ${
						selectedValue === ANSWER_MAP.NEUTRAL
							? "border-slate-300/70 bg-slate-100/10 text-slate-100"
							: "border-slate-700/70 text-slate-300 hover:border-slate-500 hover:text-slate-100"
					}`}
				>
					Neither / No preference
				</button>
			</div>

			<div className="mt-6 flex items-center justify-between text-sm text-slate-400">
				<button
					onClick={onBack}
					type="button"
					disabled={questionIndex === 0}
					className={`transition ${questionIndex === 0 ? "cursor-not-allowed text-slate-600" : "text-slate-300 hover:text-white"}`}
				>
					Back
				</button>
				<button
					onClick={onSkip}
					type="button"
					className="text-slate-300 transition hover:text-white"
				>
					Skip
				</button>
			</div>
		</section>
	);
}
