
import {
  Database,
  Search,
  Network,
  MessageSquareText,
  Brain,
  FileCheck,
  type LucideIcon,
} from "lucide-react";

import { SectionHeading } from "@/components/marketing/section-heading";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { features } from "@/lib/constants";

const iconMap: Record<string, LucideIcon> = {
  Database,
  Search,
  Network,
  MessageSquareText,
  Brain,
  FileCheck,
};

export function Features() {
  return (
    <section
      id="features"
      className="relative overflow-hidden border-t border-[#E4E1D7] bg-[#EFEEE6] py-20"
    >

      {/* Soft green background tint */}
      <div className="pointer-events-none absolute inset-0">
        <div className="absolute left-1/2 top-1/2 size-[500px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#A3B18A]/15 blur-[120px]" />
      </div>

      <div className="relative mx-auto max-w-6xl space-y-10 px-6 lg:px-10">

        {/* Updated feature section heading */}
        <SectionHeading
          badge="WHAT YOU GET"
          title="Understand your codebase. Beyond the surface."
          description="Explore repositories, understand complex implementations, and get AI-powered answers grounded in your actual source code."
        />

        {/* Compact green glass cards */}
        <div className="grid auto-rows-fr gap-4 sm:grid-cols-2 lg:grid-cols-3">

          {features.map((feature, index) => {
            const Icon = iconMap[feature.icon] ?? Database;

            return (
              <Card
                key={feature.title}
                className="group relative flex h-full flex-col gap-0 overflow-hidden rounded-[20px] border border-[#C5D2BB] bg-gradient-to-br from-[#F4F7EF] via-[#E5EDDE] to-[#D4E2CA] py-0 shadow-[0_4px_15px_rgba(65,88,58,0.07)] transition-all duration-300 hover:-translate-y-1 hover:border-[#849777] hover:shadow-[0_10px_25px_rgba(65,88,58,0.14)]"
              >

                {/* Soft glass reflection */}
                <div className="pointer-events-none absolute -right-12 -top-12 size-36 rounded-full bg-white/50 blur-3xl" />

                <CardHeader className="relative gap-0 p-5 pb-2">

                  <div className="flex items-center justify-between">

                    {/* Dark forest-green feature icon */}
                    <div className="flex size-10 items-center justify-center rounded-full border border-[#52634D]/30 bg-gradient-to-br from-[#52634D] via-[#40583E] to-[#304831] text-white shadow-[0_4px_12px_rgba(48,72,49,0.22)] transition-transform duration-300 group-hover:-rotate-6">

                      <Icon
                        className="size-[19px]"
                        strokeWidth={1.8}
                        aria-hidden="true"
                      />

                    </div>

                    {/* Feature number */}
                    <span className="font-mono text-[11px] font-medium text-[#71866A]">
                      {String(index + 1).padStart(2, "0")}
                    </span>

                  </div>

                  {/* Feature title */}
                  <CardTitle className="mt-4 text-base font-semibold tracking-tight text-[#303A32]">
                    {feature.title}
                  </CardTitle>

                </CardHeader>

                <CardContent className="relative flex flex-1 flex-col px-5 pb-6">

                  {/* Feature description */}
                  <p className="text-[13px] leading-[1.8] text-[#52634D]">
                    {feature.description}
                  </p>

                </CardContent>

              </Card>
            );
          })}

        </div>

        {/* Bottom caption */}
        <div className="flex flex-wrap items-center justify-center gap-2 text-xs font-medium text-[#71866A]">

          <span className="size-1.5 rounded-full bg-[#A3B18A]" />

          Built for deeper code understanding and evidence-based answers.

        </div>

      </div>
    </section>
  );
}
