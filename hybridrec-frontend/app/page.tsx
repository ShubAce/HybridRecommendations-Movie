import Link from "next/link";

const stats = [
	{
		value: "25M",
		label: "Ratings",
		detail: "MovieLens signals",
		accent: "text-amber-300",
	},
	{
		value: "62,423",
		label: "Movies",
		detail: "Genre and tag metadata",
		accent: "text-sky-300",
	},
	{
		value: "150,500",
		label: "Users",
		detail: "Dense interaction history",
		accent: "text-emerald-300",
	},
	{
		value: "4",
		label: "Models",
		detail: "Live fusion strategies",
		accent: "text-rose-300",
	},
];

const pillars = [
	{
		title: "Collaborative Filtering",
		tag: "CF",
		description: "SVD matrix factorization captures long-term taste and co-watch patterns.",
		tone: "from-amber-400/20 via-slate-900/10 to-transparent",
	},
	{
		title: "Content Signals",
		tag: "CB",
		description: "Genome tag embeddings enrich sparse movies and keep taste profiles fresh.",
		tone: "from-sky-400/20 via-slate-900/10 to-transparent",
	},
	{
		title: "Cold Start",
		tag: "CS",
		description: "Five quick preferences bootstrap a pseudo-user vector with low latency.",
		tone: "from-emerald-400/20 via-slate-900/10 to-transparent",
	},
];

export default function Home() {
	return (
		<div className="flex flex-col">
			<section className="relative overflow-hidden border-b border-slate-800/70">
				<div
					className="absolute inset-0 bg-grid opacity-35"
					aria-hidden="true"
				/>
				<div
					className="absolute -top-36 right-[-15%] h-105 w-105 rounded-full bg-linear-to-br from-amber-400/25 via-sky-400/20 to-transparent blur-3xl"
					aria-hidden="true"
				/>
				<div
					className="absolute -bottom-44 left-[-12%] h-90 w-90 rounded-full bg-linear-to-tr from-emerald-400/20 via-slate-900/10 to-transparent blur-3xl"
					aria-hidden="true"
				/>

				<div className="relative mx-auto flex w-full max-w-6xl flex-col gap-12 px-6 py-20 lg:py-28">
					<div className="max-w-2xl">
						<p className="animate-fade-in text-xs uppercase tracking-[0.38em] text-slate-400">Hybrid recommender system</p>
						<h1 className="font-display mt-4 text-4xl font-semibold text-white sm:text-5xl lg:text-6xl">
							Personalized movie recommendations without the cold start penalty.
						</h1>
						<p
							className="mt-5 text-lg text-slate-300 animate-fade-up"
							style={{ animationDelay: "120ms" }}
						>
							Hybrid CF and content ranking with cold start routing and MovieLens 25M scale metrics.
						</p>
						<div
							className="mt-8 flex flex-col gap-3 sm:flex-row animate-fade-up"
							style={{ animationDelay: "200ms" }}
						>
							<Link
								className="inline-flex items-center justify-center rounded-full border border-slate-700/80 bg-slate-900/70 px-6 py-3 text-sm font-semibold text-slate-100 backdrop-blur transition hover:border-slate-500 hover:bg-slate-900/90"
								href="/recommend/42"
							>
								Try as returning user
							</Link>
							<Link
								className="inline-flex items-center justify-center rounded-full border border-slate-700/60 bg-white/5 px-6 py-3 text-sm font-semibold text-slate-200 transition hover:border-slate-500 hover:bg-white/10"
								href="/cold-start"
							>
								New user quiz
							</Link>
							<Link
								className="inline-flex items-center justify-center rounded-full border border-transparent px-6 py-3 text-sm font-semibold text-slate-300 transition hover:border-slate-600/60 hover:text-white"
								href="/movies"
							>
								Explore movies
							</Link>
						</div>
					</div>

					<div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
						{stats.map((stat, index) => (
							<div
								key={stat.label}
								className="rounded-2xl border border-slate-800/70 bg-slate-900/60 p-4 shadow-glow backdrop-blur animate-fade-up"
								style={{ animationDelay: `${240 + index * 70}ms` }}
							>
								<div className={`text-2xl font-semibold ${stat.accent}`}>{stat.value}</div>
								<div className="mt-1 text-sm text-slate-200">{stat.label}</div>
								<div className="mt-2 text-xs text-slate-400">{stat.detail}</div>
							</div>
						))}
					</div>
				</div>
			</section>

			<section className="mx-auto w-full max-w-6xl px-6 py-16">
				<div className="flex flex-col gap-10">
					<div className="max-w-2xl">
						<p className="text-xs uppercase tracking-[0.38em] text-slate-400">How it works</p>
						<h2 className="font-display mt-4 text-3xl text-white sm:text-4xl">Three signals, one ranking pipeline.</h2>
						<p className="mt-4 text-base text-slate-300">
							Each request blends collaborative, content, and cold start signals with a unified scorer to keep recommendations reliable
							for every user stage.
						</p>
					</div>

					<div className="grid gap-6 md:grid-cols-3">
						{pillars.map((pillar, index) => (
							<div
								key={pillar.title}
								className="relative overflow-hidden rounded-2xl border border-slate-800/80 bg-slate-900/70 p-6 shadow-glow animate-fade-up"
								style={{ animationDelay: `${120 + index * 120}ms` }}
							>
								<div
									className={`absolute inset-0 bg-linear-to-br ${pillar.tone} opacity-80`}
									aria-hidden="true"
								/>
								<div className="relative flex items-center gap-3">
									<span className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-950 text-xs font-semibold text-slate-100">
										{pillar.tag}
									</span>
									<h3 className="text-lg font-semibold text-white">{pillar.title}</h3>
								</div>
								<p className="relative mt-4 text-sm text-slate-300">{pillar.description}</p>
							</div>
						))}
					</div>
				</div>
			</section>
		</div>
	);
}
