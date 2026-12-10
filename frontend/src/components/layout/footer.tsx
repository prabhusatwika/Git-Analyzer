
import Link from "next/link";
import { ArrowRight, Bot } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { footerLinks, siteConfig } from "@/lib/constants";

export function Footer() {
  return (
    <footer className="relative overflow-hidden border-t border-[#849777]/50 bg-gradient-to-br from-[#354A34] via-[#52634D] to-[#657B5D]">

      {/* Soft ambient glass reflections */}
      <div
        className="pointer-events-none absolute inset-0"
        aria-hidden="true"
      >

        <div className="absolute -left-32 -top-40 size-[400px] rounded-full bg-[#A3B18A]/15 blur-[120px]" />

        <div className="absolute -right-32 bottom-0 size-[400px] rounded-full bg-[#C8DBB9]/15 blur-[120px]" />

        <div className="absolute bottom-0 left-1/3 size-[300px] rounded-full bg-white/5 blur-[100px]" />

      </div>

      {/* Subtle top glass highlight */}
      <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white/40 to-transparent" />

      <div className="relative mx-auto max-w-7xl px-6 py-16 lg:px-10">

        <div className="grid gap-12 md:grid-cols-2 lg:grid-cols-5">

          {/* Brand section */}
          <div className="space-y-5 lg:col-span-2">

            <Link
              href="/"
              className="group flex items-center gap-3 font-semibold tracking-tight text-[#FFFEFA]"
            >

              {/* RepoMind AI Robot Logo */}
              <span className="flex size-10 shrink-0 items-center justify-center rounded-full border border-white/40 bg-gradient-to-br from-[#71866A] to-[#40583E] text-white shadow-lg shadow-black/10 transition-transform duration-300 group-hover:scale-105">

                <Bot
                  className="size-[23px]"
                  strokeWidth={1.8}
                  aria-hidden="true"
                />

              </span>

              <span className="text-lg">
                {siteConfig.name}
              </span>

            </Link>

            {/* Updated application tagline */}
            <p className="max-w-xs text-sm leading-7 text-[#E3EDDB]">
              {siteConfig.tagline}
            </p>

            {/* Get Started Free — redirects to login */}
            <Button
              size="sm"
              className="group gap-2 rounded-lg border border-white/40 bg-[#F5F3EC] font-semibold text-[#40583E] shadow-md transition-all duration-300 hover:-translate-y-0.5 hover:bg-white hover:text-[#304831] hover:shadow-lg"
              render={<Link href="/login" prefetch={false} />}
            >
              Get Started Free

              <ArrowRight className="size-3.5 transition-transform duration-300 group-hover:translate-x-1" />

            </Button>

          </div>

          {/* Updated footer navigation */}
          <FooterColumn
            title="Product"
            links={footerLinks.product}
          />

          <FooterColumn
            title="Company"
            links={footerLinks.company}
          />

          <FooterColumn
            title="Legal"
            links={footerLinks.legal}
          />

        </div>

        {/* Glass separator */}
        <Separator className="my-9 bg-white/20" />

        {/* Copyright section */}
        <div className="flex flex-col items-center justify-between gap-4 text-sm text-[#DCE8D4] sm:flex-row">

          <p>
            &copy; {new Date().getFullYear()} {siteConfig.name}. All rights reserved.
          </p>

          <p>
            Built for curious developers and deeper code understanding.
          </p>

        </div>

      </div>

    </footer>
  );
}

function FooterColumn({
  title,
  links,
}: {
  title: string;
  links: readonly { label: string; href: string }[];
}) {
  return (
    <div className="space-y-5">

      <h3 className="text-sm font-semibold text-[#FFFEFA]">
        {title}
      </h3>

      <ul className="space-y-3">

        {links.map((link) => (
          <li key={link.label}>

            <Link
              href={link.href}
              className="inline-block text-sm text-[#DCE8D4] transition-all duration-200 hover:translate-x-1 hover:text-white"
            >
              {link.label}
            </Link>

          </li>
        ))}

      </ul>

    </div>
  );
}
