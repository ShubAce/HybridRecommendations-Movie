import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { Movie } from "@/lib/types";

type UseSimilarMoviesResult = {
	movies: Movie[];
	latencyMs: number | null;
	loading: boolean;
	error: string | null;
	refresh: () => void;
};

export function useSimilarMovies(movieId: number, n = 10, useOriginalId = true): UseSimilarMoviesResult {
	const [movies, setMovies] = useState<Movie[]>([]);
	const [latencyMs, setLatencyMs] = useState<number | null>(null);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const [refreshIndex, setRefreshIndex] = useState(0);
	const requestId = useRef(0);

	const refresh = useCallback(() => {
		setRefreshIndex((index) => index + 1);
	}, []);

	useEffect(() => {
		if (!movieId || Number.isNaN(movieId)) {
			setMovies([]);
			setLatencyMs(null);
			setError("Invalid movie id.");
			setLoading(false);
			return;
		}

		const current = ++requestId.current;
		setLoading(true);
		setError(null);

		api.similar(movieId, n, useOriginalId)
			.then((response) => {
				if (current !== requestId.current) return;
				setMovies(response.similar ?? []);
				setLatencyMs(response.latency_ms ?? null);
			})
			.catch((err: Error) => {
				if (current !== requestId.current) return;
				setError(err.message || "Unable to load similar movies.");
				setMovies([]);
				setLatencyMs(null);
			})
			.finally(() => {
				if (current !== requestId.current) return;
				setLoading(false);
			});
	}, [movieId, n, useOriginalId, refreshIndex]);

	return { movies, latencyMs, loading, error, refresh };
}
