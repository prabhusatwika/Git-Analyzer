
import { SectionHeading } from "@/components/marketing/section-heading";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { faqs } from "@/lib/constants";

export function FAQ() {
  return (
    <section
      id="faq"
      className="relative overflow-hidden border-t border-[#E4E1D7] bg-[#EFEEE6] py-24"
    >

      {/* Soft ambient background */}
      <div
        className="pointer-events-none absolute inset-0"
        aria-hidden="true"
      >

        <div className="absolute -left-32 top-20 size-[400px] rounded-full bg-[#A3B18A]/20 blur-[120px]" />

        <div className="absolute -right-32 bottom-0 size-[380px] rounded-full bg-[#D8C8A8]/20 blur-[120px]" />

        <div className="absolute left-1/2 top-1/3 size-[400px] -translate-x-1/2 rounded-full bg-[#C8DBB9]/25 blur-[110px]" />

      </div>

      <div className="relative mx-auto max-w-6xl space-y-12 px-6">

        {/* Updated section heading */}
        <SectionHeading
          badge="FAQ"
          title="Curious about RepoMind AI?"
          description="Discover how RepoMind AI understands your repository, retrieves relevant code, and generates evidence-based answers."
        />

        {/* Glass FAQ container */}
        <div className="relative mx-auto max-w-3xl">

          <div className="relative overflow-hidden rounded-2xl border border-white/90 bg-gradient-to-br from-[#FFFEFA]/90 via-[#F0F4E9]/85 to-[#DCE8D4]/90 shadow-[0_12px_40px_rgba(65,88,58,0.12)] backdrop-blur-2xl">

            {/* Soft glass reflections */}
            <div className="pointer-events-none absolute -right-16 -top-16 size-56 rounded-full bg-white/60 blur-3xl" />

            <div className="pointer-events-none absolute -bottom-20 -left-16 size-48 rounded-full bg-[#A3B18A]/20 blur-3xl" />

            {/* Top glass highlight */}
            <div className="pointer-events-none absolute inset-x-8 top-0 h-px bg-gradient-to-r from-transparent via-white to-transparent" />

            {/* Application-specific FAQ accordion */}
            <Accordion className="relative px-4 py-3 sm:px-6">

              {faqs.map((faq, index) => (
                <AccordionItem
                  key={faq.question}
                  value={`faq-${index}`}
                  className="rounded-xl border-b border-[#C8D8BF]/70 px-4 transition-colors duration-300 last:border-b-0 hover:bg-white/40 data-[state=open]:bg-[#DCE8D4]/70 data-[open]:bg-[#DCE8D4]/70"
                >

                  {/* Question */}
                  <AccordionTrigger className="py-5 text-left text-base font-bold tracking-tight text-[#40583E] transition-colors duration-300 hover:text-[#304831] hover:no-underline [&_svg]:text-[#71866A]">

                    {faq.question}

                  </AccordionTrigger>

                  {/* Answer */}
                  <AccordionContent className="pb-5 text-sm font-medium leading-7 text-[#52634D]">

                    {faq.answer}

                  </AccordionContent>

                </AccordionItem>
              ))}

            </Accordion>

          </div>

        </div>

      </div>
    </section>
  );
}
