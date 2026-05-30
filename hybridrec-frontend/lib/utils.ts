export function cn(...classes: Array<string | false | null | undefined>) {
	return classes.filter(Boolean).join(" ");
}

export function formatScore(score: number | null | undefined) {
	if (score === null || score === undefined) return "N/A";
	return score.toFixed(2);
}

export function truncate(text: string, max = 60) {
	if (text.length <= max) return text;
	return `${text.slice(0, Math.max(0, max - 1))}...`;
}
