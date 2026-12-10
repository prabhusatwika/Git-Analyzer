
import { SectionHeading } from "@/components/marketing/section-heading";
import { steps } from "@/lib/constants";

export function HowItWorks() {
  return (
    <section id="how-it-works" className="py-24">
      <div className="mx-auto max-w-6xl space-y-16 px-6">

        {/* Updated section heading */}
        <SectionHeading
          badge="HOW IT WORKS"
          title="Connect. Ask. Understand."
          description="From connecting your GitHub repository to receiving source-grounded AI answers, explore your codebase in three simple steps."
        />

        {/* Repository understanding workflow */}
        <div className="grid gap-8 md:grid-cols-3">

          {steps.map((step, index) => (
            <div
              key={step.step}
              className="relative flex flex-col gap-4"
            >

              {/* Sage-green connecting line */}
              {index < steps.length - 1 && (
                <div className="absolute left-20 right-[-1rem] top-8 hidden h-px bg-gradient-to-r from-[#A3B18A] to-[#C8DBB9] md:block" />
              )}

              {/* Glassy green step number */}
              <div className="relative flex size-16 items-center justify-center overflow-hidden rounded-2xl border border-white/90 bg-gradient-to-br from-[#F5F8EF]/90 via-[#DCE8D4]/85 to-[#B9CEAF]/90 font-mono text-xl font-semibold text-[#40583E] shadow-[0_6px_20px_rgba(65,88,58,0.12)] backdrop-blur-xl transition-all duration-300 hover:-translate-y-1 hover:shadow-[0_10px_25px_rgba(65,88,58,0.20)]">

                {/* Soft glass reflection */}
                <div className="pointer-events-none absolute -right-5 -top-5 size-16 rounded-full bg-white/50 blur-xl" />

                <span className="relative">
                  {step.step}
                </span>

              </div>

              {/* Actual RAG workflow content */}
              <div className="space-y-3">

                <h3 className="text-lg font-bold tracking-tight text-[#303A32]">
                  {step.title}
                </h3>

                <p className="text-sm font-medium leading-7 text-[#657260]">
                  {step.description}
                </p>

              </div>

            </div>
          ))}

        </div>

        {/* Bottom caption */}
        <div className="flex flex-wrap items-center justify-center gap-2 text-xs font-medium text-[#71866A]">

          <span className="size-1.5 rounded-full bg-[#A3B18A]" />

          Powered by intelligent retrieval and source-grounded AI.

        </div>

      </div>
    </section>
  );
}
