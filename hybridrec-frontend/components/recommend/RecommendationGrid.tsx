import type { Movie } from "@/lib/types";
import RecommendationCard from "@/components/recommend/RecommendationCard";

type RecommendationGridProps = {
	movies: Movie[];
};

export default function RecommendationGrid({ movies }: RecommendationGridProps) {
	return (
		<div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
			{movies.map((movie) => (
				<RecommendationCard
					key={movie.movie_id}
					movie={movie}
				/>
			))}
		</div>
	);
}
