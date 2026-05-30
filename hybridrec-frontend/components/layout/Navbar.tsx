"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const navItems = [
	{ label: "Home", href: "/" },
	{ label: "Discover", href: "/cold-start" },
	{ label: "Movies", href: "/movies" },
	{ label: "Compare", href: "/compare" },
];

const githubUrl = "https://github.com";

function isActivePath(pathname: string, href: string) {
	if (href === "/") return pathname === "/";
	return pathname.startsWith(href);
}

export default function Navbar() {
	const pathname = usePathname();

	return (
		<header className="sticky top-0 z-40 border-b border-slate-800/70 bg-slate-950/75 backdrop-blur">
			<div className="mx-auto grid w-full max-w-6xl grid-cols-[1fr_auto_1fr] items-center gap-4 px-6 py-4">
				<Link
					href="/"
					className="flex items-center gap-3"
				>
					<span className="flex h-9 w-9 items-center justify-center rounded-xl bg-linear-to-br from-amber-300 via-sky-300 to-emerald-300 text-slate-900 shadow-glow">
						<span className="text-xs font-semibold tracking-[0.2em]">HR</span>
					</span>
					<span className="font-display text-base uppercase tracking-[0.26em] text-white">HybridRec</span>
				</Link>

				<nav className="flex items-center justify-center gap-2">
					{navItems.map((item) => {
						const active = isActivePath(pathname, item.href);
						return (
							<Link
								key={item.href}
								href={item.href}
								aria-current={active ? "page" : undefined}
								className={`group relative rounded-full px-4 py-2 text-sm font-medium transition ${
									active ? "text-white" : "text-slate-300 hover:text-white"
								}`}
							>
								<span className="relative z-10">{item.label}</span>
								<span
									className={`absolute inset-x-3 -bottom-1 h-0.5 origin-left rounded-full bg-linear-to-r from-amber-300 via-sky-300 to-emerald-300 transition ${
										active ? "scale-x-100" : "scale-x-0 group-hover:scale-x-100"
									}`}
								/>
							</Link>
						);
					})}
				</nav>

				<div className="flex items-center justify-end">
					<a
						className="rounded-full border border-slate-700/80 px-4 py-2 text-sm font-medium text-slate-200 transition hover:border-slate-500 hover:bg-slate-900"
						href={githubUrl}
						rel="noreferrer"
						target="_blank"
					>
						GitHub
					</a>
				</div>
			</div>
		</header>
	);
}
