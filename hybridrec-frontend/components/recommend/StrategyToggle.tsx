import type { Strategy } from "@/lib/types";
import { cn } from "@/lib/utils";

const STRATEGIES: Array<{ value: Strategy; label: string }> = [
	{ value: "hybrid_neural", label: "Hybrid Neural" },
	{ value: "hybrid_weighted", label: "Hybrid Weighted" },
	{ value: "cf_only", label: "CF Only" },
	{ value: "popularity", label: "Popularity" },
];

type StrategyToggleProps = {
	value: Strategy;
	onChange: (value: Strategy) => void;
};

export default function StrategyToggle({ value, onChange }: StrategyToggleProps) {
	return (
		<div className="flex flex-wrap gap-2">
			{STRATEGIES.map((strategy) => {
				const active = strategy.value === value;

				return (
					<button
						key={strategy.value}
						type="button"
						onClick={() => onChange(strategy.value)}
						className={cn(
							"rounded-full px-4 py-2 text-xs font-semibold uppercase tracking-wide transition",
							active
								? "bg-slate-100 text-slate-900"
								: "border border-slate-700/70 text-slate-300 hover:border-slate-500 hover:text-slate-100",
						)}
					>
						{strategy.label}
					</button>
				);
			})}
		</div>
	);
}
