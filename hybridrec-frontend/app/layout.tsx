import type { Metadata } from "next";
import { Fraunces, Space_Grotesk } from "next/font/google";
import Navbar from "@/components/layout/Navbar";
import "./globals.css";

const spaceGrotesk = Space_Grotesk({
	variable: "--font-space",
	subsets: ["latin"],
});

const fraunces = Fraunces({
	variable: "--font-fraunces",
	subsets: ["latin"],
});

export const metadata: Metadata = {
	title: "HybridRec",
	description: "Hybrid movie recommendations with collaborative filtering, content signals, and cold start support.",
};

export default function RootLayout({
	children,
}: Readonly<{
	children: React.ReactNode;
}>) {
	return (
		<html
			lang="en"
			className={`${spaceGrotesk.variable} ${fraunces.variable} h-full antialiased`}
		>
			<body className="min-h-full bg-slate-950 text-slate-100">
				<div className="flex min-h-full flex-col">
					<Navbar />
					<main className="flex-1">{children}</main>
				</div>
			</body>
		</html>
	);
}
