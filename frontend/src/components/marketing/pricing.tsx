
import { Check } from "lucide-react";

import { SectionHeading } from "@/components/marketing/section-heading";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { pricingPlans } from "@/lib/constants";
import { cn } from "@/lib/utils";

export function Pricing() {
  return (
    <section
      id="pricing"
      className="relative overflow-hidden border-t border-[#E4E1D7] bg-[#EFEEE6] py-24"
    >

      {/* Soft ambient background */}
      <div className="pointer-events-none absolute inset-0">

        <div className="absolute -left-32 top-24 size-[400px] rounded-full bg-[#A3B18A]/20 blur-[120px]" />

        <div className="absolute -right-32 bottom-12 size-[400px] rounded-full bg-[#D8C8A8]/25 blur-[120px]" />

        <div className="absolute left-1/2 top-1/3 size-[450px] -translate-x-1/2 rounded-full bg-[#C8DBB9]/25 blur-[120px]" />

      </div>

      <div className="relative mx-auto max-w-6xl space-y-16 px-6">

        {/* Original section heading */}
        <SectionHeading
          badge="Pricing"
          title="Simple plans that scale with your team"
          description="Start free, upgrade when you need deeper analysis across more repositories."
        />

        {/* Pricing cards */}
        <div className="grid gap-6 lg:grid-cols-3">

          {pricingPlans.map((plan) => (
            <Card
              key={plan.name}
              className={cn(
                "group relative flex flex-col rounded-2xl border backdrop-blur-2xl transition-all duration-500 ease-out hover:-translate-y-1",

                /* Starter plan */
                plan.name === "Starter" &&
                  "border-white/90 bg-gradient-to-br from-[#FFFEFA]/95 via-[#F0F4E9]/85 to-[#DCE8D4]/90 shadow-[0_8px_30px_rgba(65,88,58,0.08)] hover:border-[#A3B18A] hover:shadow-[0_18px_40px_rgba(65,88,58,0.15)]",

                /* Enterprise plan */
                plan.name === "Enterprise" &&
                  "border-white/90 bg-gradient-to-br from-[#FFFEFA]/95 via-[#F5F0E5]/85 to-[#E4DDC9]/90 shadow-[0_8px_30px_rgba(65,88,58,0.08)] hover:border-[#A3B18A] hover:shadow-[0_18px_40px_rgba(65,88,58,0.15)]",

                /* Highlighted Team plan */
                plan.highlighted &&
                  "border-[#849777] bg-gradient-to-br from-[#40583E] via-[#526B50] to-[#71866A] text-white shadow-[0_15px_45px_rgba(65,88,58,0.25)] ring-1 ring-[#A3B18A]/40 hover:shadow-[0_22px_50px_rgba(65,88,58,0.30)]",
              )}
            >

              {/* Glass reflections */}
              <div className="pointer-events-none absolute inset-0 overflow-hidden rounded-2xl">

                <div
                  className={cn(
                    "absolute -right-16 -top-16 size-48 rounded-full blur-3xl transition-all duration-500",
                    plan.highlighted
                      ? "bg-white/15 group-hover:bg-white/25"
                      : "bg-white/60 group-hover:bg-white/80",
                  )}
                />

                <div
                  className={cn(
                    "absolute -bottom-20 -left-16 size-48 rounded-full blur-3xl",
                    plan.highlighted
                      ? "bg-[#C8DBB9]/15"
                      : "bg-[#A3B18A]/15",
                  )}
                />

                <div className="absolute inset-x-6 top-0 h-px bg-gradient-to-r from-transparent via-white/80 to-transparent" />

              </div>

              {/* Most Popular badge */}
              {plan.highlighted && (
                <Badge className="absolute -top-3 left-1/2 z-10 -translate-x-1/2 rounded-full border border-[#C8DBB9] bg-[#DCE8D4] px-4 py-1 font-semibold text-[#40583E] shadow-md hover:bg-[#DCE8D4]">
                  Most Popular
                </Badge>
              )}

              {/* Plan header */}
              <CardHeader className="relative">

                <CardTitle
                  className={cn(
                    "text-xl",
                    plan.highlighted
                      ? "text-white"
                      : "text-[#303A32]",
                  )}
                >
                  {plan.name}
                </CardTitle>

                <CardDescription
                  className={cn(
                    plan.highlighted
                      ? "text-[#EDF3E7]"
                      : "text-[#657260]",
                  )}
                >
                  {plan.description}
                </CardDescription>

                <div className="pt-4">

                  <span
                    className={cn(
                      "text-4xl font-semibold",
                      plan.highlighted
                        ? "text-white"
                        : "text-[#303A32]",
                    )}
                  >
                    {plan.price}
                  </span>

                  {plan.period && (
                    <span
                      className={cn(
                        "ml-2 text-sm",
                        plan.highlighted
                          ? "text-[#E3EDDB]"
                          : "text-[#71866A]",
                      )}
                    >
                      {plan.period}
                    </span>
                  )}

                </div>

              </CardHeader>

              {/* Original plan features */}
              <CardContent className="relative flex-1">

                <ul className="space-y-3">

                  {plan.features.map((feature) => (
                    <li
                      key={feature}
                      className="flex items-start gap-2 text-sm"
                    >

                      <Check
                        className={cn(
                          "mt-0.5 size-4 shrink-0",
                          plan.highlighted
                            ? "text-[#DCE8D4]"
                            : "text-[#52634D]",
                        )}
                      />

                      <span
                        className={cn(
                          plan.highlighted
                            ? "text-[#FFFEFA]"
                            : "text-[#52634D]",
                        )}
                      >
                        {feature}
                      </span>

                    </li>
                  ))}

                </ul>

              </CardContent>

              {/* Original plan buttons */}
              <CardFooter className="relative">

                <Button
                  variant={plan.highlighted ? "default" : "outline"}
                  className={cn(
                    "w-full rounded-xl font-semibold transition-all duration-300",

                    plan.highlighted
                      ? "border border-white/60 bg-[#F5F3EC] text-[#40583E] shadow-md hover:bg-white hover:text-[#304831]"

                      : "border-[#A3B18A] bg-white/50 text-[#52634D] backdrop-blur-xl hover:border-[#52634D] hover:bg-[#52634D] hover:text-white",
                  )}
                >
                  {plan.cta}
                </Button>

              </CardFooter>

            </Card>
          ))}

        </div>

      </div>
    </section>
  );
}
