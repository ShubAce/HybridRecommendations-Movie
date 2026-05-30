import { cn } from "@/lib/utils";

const GENRE_COLORS: Record<string, string> = {
	Action: "border-rose-400/40 bg-rose-500/10 text-rose-200",
	Adventure: "border-orange-400/40 bg-orange-500/10 text-orange-200",
	Animation: "border-amber-300/40 bg-amber-400/10 text-amber-100",
	Comedy: "border-lime-400/40 bg-lime-500/10 text-lime-200",
	Crime: "border-slate-500/40 bg-slate-500/10 text-slate-200",
	Documentary: "border-cyan-400/40 bg-cyan-500/10 text-cyan-200",
	Drama: "border-blue-400/40 bg-blue-500/10 text-blue-200",
	Fantasy: "border-fuchsia-400/40 bg-fuchsia-500/10 text-fuchsia-200",
	Horror: "border-red-400/40 bg-red-500/10 text-red-200",
	Musical: "border-pink-400/40 bg-pink-500/10 text-pink-200",
	Romance: "border-pink-400/40 bg-pink-500/10 text-pink-200",
	"Sci-Fi": "border-indigo-400/40 bg-indigo-500/10 text-indigo-200",
	Thriller: "border-slate-400/40 bg-slate-500/10 text-slate-200",
	War: "border-stone-400/40 bg-stone-500/10 text-stone-200",
	Western: "border-amber-500/40 bg-amber-500/10 text-amber-200",
};

type GenreBadgeProps = {
	genre: string;
};

export default function GenreBadge({ genre }: GenreBadgeProps) {
	const tone = GENRE_COLORS[genre] ?? "border-slate-700/70 bg-slate-800/60 text-slate-300";

	return <span className={cn("rounded-full border px-2.5 py-1 text-xs font-medium uppercase tracking-wide", tone)}>{genre}</span>;
}
