export interface Movie {
	movie_id: number;
	original_id?: number | null;
	title: string;
	genres: string[];
	release_year: number | null;
	predicted_score?: number;
}

export interface MoviesResponse {
	movies: Movie[];
	count: number;
	offset: number;
}

export interface SimilarResponse {
	similar: Movie[];
	latency_ms: number;
}

export interface RecommendResponse {
	user_id: number;
	n_interactions: number | null;
	strategy: string;
	recommendations: Movie[];
	latency_ms: number;
}

export interface ColdStartResponse {
	recommendations: Movie[];
	pseudo_vector_norm: number | null;
	fallback: boolean;
	latency_ms: number;
}

export interface QuizQuestion {
	id: number;
	movie_a: { movieId: number; title: string; genres: string };
	movie_b: { movieId: number; title: string; genres: string };
	dimension: string;
}

export interface HealthResponse {
	status: string;
	models_loaded: string[];
	n_users: number;
	n_items: number;
	strategies: string[];
}

export interface MetricsResponse {
	models?: Record<string, Record<string, number>>;
	note?: string;
	error?: string;
}

export type Strategy = "hybrid_neural" | "hybrid_weighted" | "cf_only" | "popularity";
