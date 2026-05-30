import Link from "next/link";
import GenreBadge from "@/components/shared/GenreBadge";
import type { Movie } from "@/lib/types";
import { cn, truncate } from "@/lib/utils";

type MovieCardProps = {
	movie: Movie;
	compact?: boolean;
};

export default function MovieCard({ movie, compact = false }: MovieCardProps) {
	const movieId = movie.original_id ?? movie.movie_id;
	const genres = movie.genres?.length ? movie.genres.slice(0, 3) : ["Unknown"];

	return (
		<Link
			href={`/movies/${movieId}`}
			className={cn(
				"group flex h-full flex-col rounded-2xl border border-slate-800/70 bg-slate-900/70 p-4 transition hover:border-slate-600/80 hover:bg-slate-900",
				compact && "w-56 shrink-0 snap-start",
			)}
		>
			<div className="flex items-center justify-between text-xs uppercase tracking-[0.28em] text-slate-500">
				<span>Movie</span>
				<span className="rounded-full border border-slate-700/70 px-2 py-1 text-[10px] text-slate-400">View</span>
			</div>
			<h3 className="mt-3 text-base font-semibold text-white">{truncate(movie.title, compact ? 40 : 48)}</h3>
			<p className="text-xs text-slate-400">{movie.release_year ? `Released ${movie.release_year}` : "Release year N/A"}</p>
			<div className="mt-3 flex flex-wrap gap-2">
				{genres.map((genre) => (
					<GenreBadge
						key={`${movie.movie_id}-${genre}`}
						genre={genre}
					/>
				))}
			</div>
			<span className="mt-4 text-xs text-slate-500 transition group-hover:text-slate-200">Open details</span>
		</Link>
	);
}
