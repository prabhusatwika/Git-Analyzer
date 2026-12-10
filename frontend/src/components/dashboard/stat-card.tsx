
import type { LucideIcon } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

interface StatCardProps {
  icon: LucideIcon;
  label: string;
  value: string;
  hint?: string;
  className?: string;
}

export function StatCard({
  icon: Icon,
  label,
  value,
  hint,
  className,
}: StatCardProps) {
  return (
    <Card
      className={cn(
        "group relative overflow-hidden rounded-2xl border border-white/80 bg-gradient-to-br from-[#FFFEFA]/95 via-[#F5F3EC]/85 to-[#E9EDE2]/75 shadow-[0_8px_30px_rgba(48,58,50,0.07)] backdrop-blur-xl transition-all duration-300 hover:-translate-y-1 hover:border-[#849777]/50 hover:shadow-[0_14px_36px_rgba(48,58,50,0.12)]",
        className,
      )}
    >
      <div className="pointer-events-none absolute -right-10 -top-10 size-32 rounded-full bg-[#849777]/10 blur-3xl transition-all duration-500 group-hover:bg-[#849777]/20" />

      <CardHeader className="relative flex flex-row items-center justify-between space-y-0 pb-3">
        <CardTitle className="text-sm font-medium tracking-wide text-[#687365]">
          {label}
        </CardTitle>

        <span className="flex size-10 items-center justify-center rounded-xl border border-[#849777]/20 bg-[#E8EADF]/70 shadow-sm backdrop-blur-md transition-transform duration-300 group-hover:scale-105">
          <Icon className="size-[19px] text-[#52634D]" />
        </span>
      </CardHeader>

      <CardContent className="relative">
        <p className="text-3xl font-bold tracking-tight text-[#303A32] tabular-nums">
          {value}
        </p>

        {hint && (
          <p className="mt-2 text-xs leading-5 text-[#85877D]">
            {hint}
          </p>
        )}

        <div className="mt-4 h-px w-full bg-gradient-to-r from-[#849777]/30 via-[#849777]/10 to-transparent" />
      </CardContent>
    </Card>
  );
}
