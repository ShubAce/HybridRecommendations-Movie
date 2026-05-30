import type {
	ColdStartResponse,
	HealthResponse,
	MetricsResponse,
	Movie,
	MoviesResponse,
	QuizQuestion,
	RecommendResponse,
	SimilarResponse,
} from "@/lib/types";

const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api/v1";

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
	const res = await fetch(`${BASE}${path}`, {
		headers: { "Content-Type": "application/json" },
		...options,
	});
	if (!res.ok) throw new Error(`API error ${res.status}: ${path}`);
	return res.json();
}

export const api = {
	health: () => apiFetch<HealthResponse>("/health"),

	recommend: (userId: number, n = 10, strategy = "hybrid_neural") =>
		apiFetch<RecommendResponse>(`/recommend/${userId}?n=${n}&strategy=${strategy}`),

	coldStartQuestions: () => apiFetch<{ questions: QuizQuestion[]; total: number }>("/recommend/cold-start/questions"),

	coldStart: (preferences: number[], n = 10) =>
		apiFetch<ColdStartResponse>("/recommend/cold-start", {
			method: "POST",
			body: JSON.stringify({ preferences, n }),
		}),

	similar: (movieId: number, n = 10, useOriginalId = false) =>
		apiFetch<SimilarResponse>(`/similar/${movieId}?n=${n}${useOriginalId ? "&use_original_id=true" : ""}`),

	movies: (search?: string, limit = 20, offset = 0) =>
		apiFetch<MoviesResponse>(`/movies?${search ? `search=${encodeURIComponent(search)}&` : ""}limit=${limit}&offset=${offset}`),

	movie: (movieId: number) => apiFetch<Movie>(`/movies/${movieId}`),

	metrics: () => apiFetch<MetricsResponse>("/metrics"),
};
