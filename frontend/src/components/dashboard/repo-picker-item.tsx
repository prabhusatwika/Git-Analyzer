
import type { GitHubDisplayRepository } from "@/lib/github/repositories";
import { Badge } from "@/components/ui/badge";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { cn } from "@/lib/utils";

function formatRelativeTime(dateString: string): string {
  const date = new Date(dateString);
  const now = new Date();
  const diffMs = now.getTime() - date.getTime();
  const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));

  if (diffDays === 0) return "today";
  if (diffDays === 1) return "yesterday";
  if (diffDays < 30) return `${diffDays} days ago`;
  if (diffDays < 365) return `${Math.floor(diffDays / 30)} months ago`;
  return `${Math.floor(diffDays / 365)} years ago`;
}

interface RepoPickerItemProps {
  repo: GitHubDisplayRepository;
  selected: boolean;
}

export function RepoPickerItem({ repo, selected }: RepoPickerItemProps) {
  const updatedLabel = formatRelativeTime(repo.updatedAt);

  return (
    <label
      htmlFor={`repo-${repo.id}`}
      className={cn(
        "group relative flex cursor-pointer gap-3 overflow-hidden rounded-2xl border p-4",
        "bg-white/75 shadow-[0_2px_10px_rgba(65,88,58,0.035)]",
        "transition-all duration-300 ease-out",
        "hover:-translate-y-0.5 hover:border-[#A8BD9C]",
        "hover:bg-[#F3F7EF] hover:shadow-[0_7px_20px_rgba(65,88,58,0.08)]",
        selected
          ? "border-[#78936D] bg-gradient-to-br from-[#E7F0E1] to-[#F2F6ED] shadow-[0_5px_18px_rgba(82,107,80,0.12)] ring-1 ring-[#8BA580]/35"
          : "border-[#DCE5D6]",
      )}
    >
      {/* Selected accent */}
      {selected && (
        <span className="absolute inset-y-3 left-0 w-[3px] rounded-full bg-[#526B50]" />
      )}

      {/* Radio selection */}
      <div className="relative z-10 pt-0.5">
        <RadioGroupItem
          value={repo.id}
          id={`repo-${repo.id}`}
          className="
            size-[18px] border-[#A6B59D] text-[#526B50]
            data-[state=checked]:border-[#526B50]
            data-[state=checked]:bg-[#526B50]
            focus-visible:ring-[#8FA782]
            focus-visible:ring-offset-2
          "
        />
      </div>

      {/* Repository details */}
      <div className="min-w-0 flex-1 space-y-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={cn(
              "break-all text-sm font-bold tracking-tight transition-colors",
              selected
                ? "text-[#354E32]"
                : "text-[#3D493A] group-hover:text-[#405B3B]",
            )}
          >
            {repo.fullName}
          </span>

          <Badge
            variant="outline"
            className={cn(
              "rounded-full border px-2 py-0.5 text-[10px] font-semibold",
              repo.isPrivate
                ? "border-[#D9D2B8] bg-[#F5F0DF] text-[#88764B]"
                : "border-[#C8DCC0] bg-[#E9F2E4] text-[#526F49]",
            )}
          >
            {repo.isPrivate ? "Private" : "Public"}
          </Badge>

          {repo.language && (
            <Badge
              variant="secondary"
              className="
                rounded-full border border-[#DDE5D7]
                bg-[#F0F3EB] px-2 py-0.5
                text-[10px] font-medium text-[#687A60]
              "
            >
              {repo.language}
            </Badge>
          )}
        </div>

        {repo.description && (
          <p className="line-clamp-2 text-[12px] leading-relaxed text-[#7B8575]">
            {repo.description}
          </p>
        )}

        {/* Repository metadata */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 pt-0.5 text-[11px] font-medium text-[#788873]">
          <span className="inline-flex items-center gap-1.5">
            <span className="text-[#B18A45]">★</span>
            {repo.stars.toLocaleString()}
          </span>

          <span className="inline-flex items-center gap-1.5">
            <span className="text-[#829779]">⑂</span>
            {repo.forks.toLocaleString()}
          </span>

          <span className="text-[#929B8B]">
            Updated {updatedLabel}
          </span>
        </div>
      </div>

      {/* Selected indicator */}
      {selected && (
        <div className="absolute right-3 top-3 flex size-5 items-center justify-center rounded-full bg-[#526B50] text-white shadow-sm">
          <svg
            viewBox="0 0 20 20"
            fill="none"
            className="size-3"
            aria-hidden="true"
          >
            <path
              d="M5 10.5L8.2 13.5L15 6.5"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      )}
    </label>
  );
}

export function RepoPickerList({
  repos,
  selectedId,
  onSelect,
}: {
  repos: GitHubDisplayRepository[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  return (
    <RadioGroup
      value={selectedId ?? ""}
      onValueChange={onSelect}
      className="gap-3"
    >
      {repos.map((repo) => (
        <RepoPickerItem
          key={repo.id}
          repo={repo}
          selected={selectedId === repo.id}
        />
      ))}
    </RadioGroup>
  );
}
