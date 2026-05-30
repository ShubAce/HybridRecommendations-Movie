"use client";

import { useRef } from "react";
import MovieCard from "@/components/movies/MovieCard";
import { useSimilarMovies } from "@/hooks/useSimilarMovies";

type SimilarMoviesProps = {
	movieId: number;
};

export default function SimilarMovies({ movieId }: SimilarMoviesProps) {
	const scrollRef = useRef<HTMLDivElement | null>(null);
	const { movies, latencyMs, loading, error, refresh } = useSimilarMovies(movieId, 12, true);

	const scrollBy = (direction: number) => {
		if (!scrollRef.current) return;
		scrollRef.current.scrollBy({ left: direction * 320, behavior: "smooth" });
	};

	return (
		<section className="flex flex-col gap-4">
			<div className="flex flex-wrap items-center justify-between gap-4">
				<div>
					<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Similar movies</p>
					<p className="mt-2 text-sm text-slate-400">{latencyMs ? `Generated in ${latencyMs}ms` : "Latency pending"}</p>
				</div>
				<div className="flex items-center gap-2">
					<button
						type="button"
						onClick={() => scrollBy(-1)}
						className="rounded-full border border-slate-700/70 px-3 py-1 text-xs font-semibold uppercase tracking-[0.24em] text-slate-200 transition hover:border-slate-500"
					>
						Prev
					</button>
					<button
						type="button"
						onClick={() => scrollBy(1)}
						className="rounded-full border border-slate-700/70 px-3 py-1 text-xs font-semibold uppercase tracking-[0.24em] text-slate-200 transition hover:border-slate-500"
					>
						Next
					</button>
				</div>
			</div>

			{error ? (
				<div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-5 text-sm text-rose-100">
					<p>{error}</p>
					<button
						type="button"
						onClick={refresh}
						className="mt-4 rounded-full border border-rose-400/40 px-4 py-2 text-xs font-semibold uppercase tracking-[0.24em] text-rose-100 transition hover:border-rose-300/70"
					>
						Retry
					</button>
				</div>
			) : loading ? (
				<div className="flex gap-4 overflow-hidden">
					{Array.from({ length: 6 }).map((_, index) => (
						<div
							key={index}
							className="h-48 w-56 animate-pulse rounded-2xl border border-slate-800/70 bg-slate-900/60"
						/>
					))}
				</div>
			) : (
				<div
					ref={scrollRef}
					className="flex gap-4 overflow-x-auto scroll-smooth pb-2"
				>
					{movies.map((movie) => (
						<MovieCard
							key={movie.movie_id}
							movie={movie}
							compact
						/>
					))}
				</div>
			)}
		</section>
	);
}
