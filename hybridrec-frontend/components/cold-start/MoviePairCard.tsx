type MoviePairCardProps = {
	title: string;
	genres: string;
	label: string;
	selected: boolean;
	onChoose: () => void;
};

function formatGenres(genres: string) {
	return genres.split("|").join(" / ");
}

export default function MoviePairCard({ title, genres, label, selected, onChoose }: MoviePairCardProps) {
	return (
		<div
			className={`flex h-full flex-col gap-4 rounded-2xl border border-slate-800/80 bg-slate-900/70 p-6 transition ${
				selected ? "ring-2 ring-sky-300/60 bg-slate-800/90" : "hover:border-slate-600/80"
			}`}
		>
			<div className="flex items-center justify-between text-xs uppercase tracking-[0.28em] text-slate-500">
				<span>Option {label}</span>
				{selected ? <span className="rounded-full border border-slate-400/50 px-2 py-1 text-[10px] text-slate-200">Selected</span> : null}
			</div>
			<div>
				<h3 className="text-lg font-semibold text-white">{title}</h3>
				<p className="mt-2 text-sm text-slate-400">{formatGenres(genres)}</p>
			</div>
			<button
				onClick={onChoose}
				type="button"
				className="mt-auto inline-flex items-center justify-center rounded-full border border-slate-700/70 bg-slate-950/40 px-4 py-2 text-xs font-semibold uppercase tracking-[0.24em] text-slate-200 transition hover:border-slate-500 hover:bg-slate-950/70"
			>
				Choose this
			</button>
		</div>
	);
}
