import Link from "next/link";
import GenreBadge from "@/components/shared/GenreBadge";
import type { Movie } from "@/lib/types";
import { formatScore, truncate } from "@/lib/utils";

type RecommendationCardProps = {
	movie: Movie;
};

export default function RecommendationCard({ movie }: RecommendationCardProps) {
	const scoreValue = typeof movie.predicted_score === "number" ? Math.max(0, Math.min(1, movie.predicted_score)) : null;
	const genres = movie.genres?.length ? movie.genres.slice(0, 3) : ["Unknown"];
	const movieId = movie.original_id ?? movie.movie_id;

	return (
		<Link
			href={`/movies/${movieId}`}
			className="group flex h-full flex-col rounded-2xl border border-slate-800/70 bg-slate-900/70 p-4 transition hover:border-slate-600/80 hover:bg-slate-900"
		>
			<div className="flex items-center justify-between text-xs uppercase tracking-[0.28em] text-slate-500">
				<span>Movie</span>
				<span className="rounded-full border border-slate-700/70 px-2 py-1 text-[10px] text-slate-400">Rec</span>
			</div>
			<h3 className="mt-3 text-base font-semibold text-white">{truncate(movie.title, 44)}</h3>
			<p className="text-xs text-slate-400">{movie.release_year ? `Released ${movie.release_year}` : "Release year N/A"}</p>
			<div className="mt-3 flex flex-wrap gap-2">
				{genres.map((genre) => (
					<GenreBadge
						key={`${movie.movie_id}-${genre}`}
						genre={genre}
					/>
				))}
			</div>
			<div className="mt-5">
				<div className="flex items-center justify-between text-xs text-slate-400">
					<span>Score</span>
					<span>{scoreValue === null ? "N/A" : formatScore(scoreValue)}</span>
				</div>
				<div className="mt-2 h-1.5 rounded-full bg-slate-800">
					<div
						className="h-full rounded-full bg-linear-to-r from-sky-300 via-amber-300 to-emerald-300"
						style={{ width: `${Math.round((scoreValue ?? 0.18) * 100)}%` }}
					/>
				</div>
			</div>
			<span className="mt-4 text-xs text-slate-500 transition group-hover:text-slate-200">Find similar</span>
		</Link>
	);
}
