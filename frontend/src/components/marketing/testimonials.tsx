
import { Quote } from "lucide-react";

import { SectionHeading } from "@/components/marketing/section-heading";
import { Card, CardContent } from "@/components/ui/card";
import { testimonials } from "@/lib/constants";

export function Testimonials() {
  return (
    <section className="relative overflow-hidden bg-[#F5F3EC] py-20">

      {/* Soft green background tint */}
      <div className="pointer-events-none absolute inset-0">
        <div className="absolute left-1/2 top-1/2 size-[500px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#A3B18A]/15 blur-[120px]" />
      </div>

      <div className="relative mx-auto max-w-6xl space-y-10 px-6 lg:px-10">

        {/* Original section heading */}
        <SectionHeading
          badge="Testimonials"
          title="Trusted by engineering teams who ship fast"
          description="See how teams use RepoMind AI to reduce risk and move with confidence."
        />

        {/* Compact matching testimonial cards */}
        <div className="grid auto-rows-fr gap-4 md:grid-cols-3">

          {testimonials.map((testimonial) => (
            <Card
              key={testimonial.author}
              className="group relative flex h-full flex-col gap-0 overflow-hidden rounded-[20px] border border-[#C5D2BB] bg-gradient-to-br from-[#F4F7EF] via-[#E5EDDE] to-[#D4E2CA] py-0 shadow-[0_4px_15px_rgba(65,88,58,0.07)] transition-all duration-300 hover:-translate-y-1 hover:border-[#849777] hover:shadow-[0_10px_25px_rgba(65,88,58,0.14)]"
            >

              {/* Soft glass reflection */}
              <div className="pointer-events-none absolute -right-12 -top-12 size-36 rounded-full bg-white/50 blur-3xl" />

              <CardContent className="relative flex h-full flex-col gap-4 p-5">

                {/* Dark forest-green quote icon */}
                <div className="flex size-10 items-center justify-center rounded-xl border border-[#52634D]/30 bg-gradient-to-br from-[#52634D] via-[#40583E] to-[#304831] text-white shadow-[0_4px_12px_rgba(48,72,49,0.22)] transition-transform duration-300 group-hover:-rotate-6">

                  <Quote className="size-[18px]" />

                </div>

                {/* Original testimonial */}
                <blockquote className="flex-1 text-[13px] leading-[1.8] text-[#52634D]">

                  &ldquo;{testimonial.quote}&rdquo;

                </blockquote>

                {/* Subtle separator */}
                <div className="h-px w-full bg-[#C5D2BB]" />

                {/* Author information */}
                <div className="space-y-1">

                  <p className="text-sm font-semibold tracking-tight text-[#303A32]">

                    {testimonial.author}

                  </p>

                  <p className="text-xs leading-5 text-[#657260]">

                    {testimonial.role}, {testimonial.company}

                  </p>

                </div>

              </CardContent>

            </Card>
          ))}

        </div>

      </div>

    </section>
  );
}
