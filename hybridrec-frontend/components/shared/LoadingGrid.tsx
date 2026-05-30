type LoadingGridProps = {
	count?: number;
};

export default function LoadingGrid({ count = 12 }: LoadingGridProps) {
	return (
		<div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
			{Array.from({ length: count }).map((_, index) => (
				<div
					key={index}
					className="h-56 animate-pulse rounded-2xl border border-slate-800/70 bg-slate-900/60"
				/>
			))}
		</div>
	);
}
