
import type { Metadata } from "next";
import { Manrope, Geist_Mono } from "next/font/google";
import "./globals.css";
import { CursorGlow } from "@/components/cursor-glow";

const manrope = Manrope({
  variable: "--font-manrope",
  subsets: ["latin"],
  display: "swap",
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "RepoMind AI — Your Intelligent Code Companion",
  description:
    "Explore and understand GitHub repositories with RepoMind AI, a RAG-powered code assistant that delivers context-aware explanations, intelligent code retrieval, and verifiable source citations.",
  icons: {
    icon: "/repomind-icon.svg",
    shortcut: "/repomind-icon.svg",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${manrope.variable} ${geistMono.variable} h-full scroll-smooth antialiased`}
    >
      <body className="min-h-full flex flex-col font-sans">
        {children}
        <CursorGlow />
      </body>
    </html>
  );
}
