import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { RecommendResponse, Strategy } from "@/lib/types";

type UseRecommendationsArgs = {
	userId: number;
	strategy: Strategy;
	n?: number;
};

type UseRecommendationsResult = {
	data: RecommendResponse | null;
	loading: boolean;
	error: string | null;
	refresh: () => void;
};

export function useRecommendations({ userId, strategy, n = 16 }: UseRecommendationsArgs): UseRecommendationsResult {
	const [data, setData] = useState<RecommendResponse | null>(null);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const [refreshIndex, setRefreshIndex] = useState(0);

	const refresh = useCallback(() => {
		setRefreshIndex((index) => index + 1);
	}, []);

	useEffect(() => {
		if (!userId || Number.isNaN(userId)) {
			setError("Enter a valid user id.");
			setData(null);
			setLoading(false);
			return;
		}

		let active = true;

		setLoading(true);
		setError(null);

		api.recommend(userId, n, strategy)
			.then((response) => {
				if (!active) return;
				setData(response);
			})
			.catch((err: Error) => {
				if (!active) return;
				setError(err.message || "Unable to load recommendations.");
				setData(null);
			})
			.finally(() => {
				if (!active) return;
				setLoading(false);
			});

		return () => {
			active = false;
		};
	}, [userId, strategy, n, refreshIndex]);

	return { data, loading, error, refresh };
}
