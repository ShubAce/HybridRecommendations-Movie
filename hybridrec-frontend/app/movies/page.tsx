"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import MovieCard from "@/components/movies/MovieCard";
import MovieSearch from "@/components/movies/MovieSearch";
import LoadingGrid from "@/components/shared/LoadingGrid";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { api } from "@/lib/api";
import type { Movie } from "@/lib/types";

const PAGE_SIZE = 20;

export default function MoviesPage() {
	const [query, setQuery] = useState("");
	const debouncedQuery = useDebouncedValue(query, 300);
	const [movies, setMovies] = useState<Movie[]>([]);
	const [offset, setOffset] = useState(0);
	const [hasMore, setHasMore] = useState(true);
	const [loading, setLoading] = useState(false);
	const [loadingMore, setLoadingMore] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const requestId = useRef(0);

	const searchTerm = useMemo(() => debouncedQuery.trim(), [debouncedQuery]);

	const loadPage = useCallback(
		(nextOffset: number, replace: boolean) => {
			const current = ++requestId.current;
			replace ? setLoading(true) : setLoadingMore(true);
			setError(null);

			api.movies(searchTerm || undefined, PAGE_SIZE, nextOffset)
				.then((response) => {
					if (current !== requestId.current) return;
					setMovies((prev) => (replace ? response.movies : [...prev, ...response.movies]));
					setOffset(nextOffset);
					setHasMore(response.movies.length === PAGE_SIZE);
				})
				.catch((err: Error) => {
					if (current !== requestId.current) return;
					setError(err.message || "Unable to load movies.");
				})
				.finally(() => {
					if (current !== requestId.current) return;
					replace ? setLoading(false) : setLoadingMore(false);
				});
		},
		[searchTerm],
	);

	useEffect(() => {
		setMovies([]);
		setOffset(0);
		setHasMore(true);
		loadPage(0, true);
	}, [searchTerm, loadPage]);

	const loadMore = () => {
		if (loading || loadingMore || !hasMore) return;
		loadPage(offset + PAGE_SIZE, false);
	};

	const resultLabel = searchTerm ? `${movies.length} matches for "${searchTerm}"` : `${movies.length} movies loaded`;

	return (
		<section className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-12">
			<div className="flex flex-col gap-4">
				<p className="text-xs uppercase tracking-[0.38em] text-slate-400">Movie explorer</p>
				<h1 className="font-display text-3xl text-white sm:text-4xl">Search the catalog</h1>
				<p className="text-sm text-slate-300">Browse the MovieLens catalog with instant search and on-demand loading.</p>
			</div>

			<MovieSearch
				value={query}
				onChange={setQuery}
				onClear={() => setQuery("")}
				loading={loading}
				resultsCount={movies.length}
			/>

			<div className="flex flex-wrap items-center justify-between gap-4 text-xs uppercase tracking-[0.28em] text-slate-500">
				<span>{resultLabel}</span>
				<span>{loading ? "Searching" : ""}</span>
			</div>

			{error && !loading ? (
				<div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-sm text-rose-100">
					<p>{error}</p>
					<button
						type="button"
						onClick={() => loadPage(0, true)}
						className="mt-4 rounded-full border border-rose-400/40 px-4 py-2 text-xs font-semibold uppercase tracking-[0.24em] text-rose-100 transition hover:border-rose-300/70"
					>
						Retry
					</button>
				</div>
			) : loading && movies.length === 0 ? (
				<LoadingGrid count={12} />
			) : movies.length === 0 ? (
				<div className="rounded-2xl border border-slate-800/70 bg-slate-900/60 p-8 text-sm text-slate-300">
					No movies found. Try a different search.
				</div>
			) : (
				<div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
					{movies.map((movie) => (
						<MovieCard
							key={movie.movie_id}
							movie={movie}
						/>
					))}
				</div>
			)}

			<div className="flex items-center justify-center">
				{hasMore ? (
					<button
						type="button"
						onClick={loadMore}
						disabled={loadingMore}
						className="rounded-full border border-slate-700/70 bg-slate-900/60 px-6 py-2 text-xs font-semibold uppercase tracking-[0.28em] text-slate-200 transition hover:border-slate-500 hover:bg-slate-900/80 disabled:cursor-not-allowed disabled:opacity-60"
					>
						{loadingMore ? "Loading..." : "Load more"}
					</button>
				) : (
					<span className="text-xs uppercase tracking-[0.28em] text-slate-500">End of results</span>
				)}
			</div>
		</section>
	);
}
