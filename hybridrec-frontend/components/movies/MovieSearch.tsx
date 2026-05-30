type MovieSearchProps = {
	value: string;
	onChange: (value: string) => void;
	onClear: () => void;
	loading?: boolean;
	resultsCount?: number;
};

export default function MovieSearch({ value, onChange, onClear, loading = false, resultsCount = 0 }: MovieSearchProps) {
	return (
		<div className="flex flex-col gap-3 rounded-2xl border border-slate-800/70 bg-slate-900/60 p-4 shadow-glow">
			<label className="text-xs uppercase tracking-[0.32em] text-slate-400">
				Search movies
				<input
					type="text"
					value={value}
					onChange={(event) => onChange(event.target.value)}
					placeholder="Search titles"
					className="mt-2 w-full rounded-xl border border-slate-700/60 bg-slate-950/60 px-4 py-2 text-sm text-slate-100 outline-none transition focus:border-slate-500"
				/>
			</label>
			<div className="flex flex-wrap items-center justify-between gap-3 text-xs uppercase tracking-[0.28em] text-slate-500">
				<span>{loading ? "Searching..." : `${resultsCount} results`}</span>
				{value ? (
					<button
						type="button"
						onClick={onClear}
						className="rounded-full border border-slate-700/60 px-3 py-1 text-[10px] font-semibold text-slate-300 transition hover:border-slate-500 hover:text-white"
					>
						Clear
					</button>
				) : (
					<span className="text-slate-600">Start typing to filter</span>
				)}
			</div>
		</div>
	);
}
