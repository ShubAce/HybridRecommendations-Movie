"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import SimilarMovies from "@/components/movies/SimilarMovies";
import GenreBadge from "@/components/shared/GenreBadge";
import { api } from "@/lib/api";
import type { Movie } from "@/lib/types";

function toMovieId(raw: string | string[] | undefined) {
	if (!raw) return 0;
	const value = Array.isArray(raw) ? raw[0] : raw;
	const parsed = Number.parseInt(value, 10);
	return Number.isNaN(parsed) ? 0 : parsed;
}

export default function MovieDetailPage() {
	const params = useParams();
	const movieId = useMemo(() => toMovieId(params.movieId), [params.movieId]);
	const [movie, setMovie] = useState<Movie | null>(null);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);

	useEffect(() => {
		if (!movieId) {
			setError("Invalid movie id.");
			setMovie(null);
			setLoading(false);
			return;
		}

		let active = true;
		setLoading(true);
		setError(null);

		api.movie(movieId)
			.then((response) => {
				if (!active) return;
				setMovie(response);
			})
			.catch((err: Error) => {
				if (!active) return;
				setError(err.message || "Unable to load movie details.");
			})
			.finally(() => {
				if (!active) return;
				setLoading(false);
			});

		return () => {
			active = false;
		};
	}, [movieId]);

	if (loading) {
		return (
			<section className="mx-auto flex w-full max-w-5xl flex-col gap-8 px-6 py-12">
				<div className="h-4 w-32 animate-pulse rounded-full bg-slate-800" />
				<div className="h-10 w-3/5 animate-pulse rounded-2xl bg-slate-800" />
				<div className="h-20 w-full animate-pulse rounded-2xl bg-slate-900" />
				<div className="h-48 w-full animate-pulse rounded-2xl bg-slate-900" />
			</section>
		);
	}

	if (error) {
		return (
			<section className="mx-auto flex w-full max-w-5xl flex-col gap-6 px-6 py-12">
				<div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-rose-100">
					<p className="text-xs uppercase tracking-[0.38em] text-rose-200">Movie detail</p>
					<h1 className="font-display mt-3 text-2xl text-white">Unable to load movie.</h1>
					<p className="mt-3 text-sm text-rose-100/80">{error}</p>
					<Link
						href="/movies"
						className="mt-6 inline-flex rounded-full border border-rose-400/40 px-4 py-2 text-xs font-semibold uppercase tracking-[0.24em] text-rose-100 transition hover:border-rose-300/70"
					>
						Back to movies
					</Link>
				</div>
			</section>
		);
	}

	if (!movie) {
		return null;
	}

	const genres = movie.genres?.length ? movie.genres.slice(0, 6) : [];

	return (
		<section className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-6 py-12">
			<div className="flex flex-col gap-4">
				<Link
					className="text-xs uppercase tracking-[0.3em] text-slate-400 transition hover:text-white"
					href="/movies"
				>
					Back to movies
				</Link>
				<h1 className="font-display text-3xl text-white sm:text-4xl">{movie.title}</h1>
				<p className="text-sm text-slate-400">{movie.release_year ? `Released ${movie.release_year}` : "Release year N/A"}</p>
				<div className="flex flex-wrap gap-2">
					{genres.map((genre) => (
						<GenreBadge
							key={`${movie.movie_id}-${genre}`}
							genre={genre}
						/>
					))}
				</div>
			</div>

			<SimilarMovies movieId={movie.movie_id} />
		</section>
	);
}
