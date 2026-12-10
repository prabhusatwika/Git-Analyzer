
"use client";

import { ChevronDown, LogOut } from "lucide-react";

import {
  Avatar,
  AvatarFallback,
  AvatarImage,
} from "@/components/ui/avatar";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

import type { AuthUser } from "@/auth/types";
import { signOutUser } from "@/lib/auth/actions";

interface UserNavProps {
  user: AuthUser;
}

export function UserNav({ user }: UserNavProps) {
  const initials = (user.name ?? user.username)
    .split(" ")
    .map((part) => part[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        className="flex w-full items-center gap-3 rounded-xl bg-[#E8E8DC] px-2 py-2.5 text-left outline-none transition-colors hover:bg-[#DEDCD1] focus-visible:ring-2 focus-visible:ring-[#52634D]"
      >
        <Avatar className="size-10 shrink-0">
          {user.image && (
            <AvatarImage
              src={user.image}
              alt={user.name ?? user.username}
            />
          )}

          <AvatarFallback className="bg-[#DEDCD1] text-sm font-semibold text-[#52634D]">
            {initials}
          </AvatarFallback>
        </Avatar>

        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-semibold leading-5 text-[#303A32]">
            {user.username}
          </p>

          <p className="truncate text-xs leading-5 text-[#777B72]">
            @{user.username}
          </p>

          {user.email && (
            <p className="mt-0.5 break-all text-xs leading-4 text-[#85877D]">
              {user.email}
            </p>
          )}
        </div>

        <ChevronDown className="size-4 shrink-0 text-[#85877D]" />
      </DropdownMenuTrigger>

      <DropdownMenuContent align="end" className="w-56">
        <DropdownMenuGroup>
          <DropdownMenuLabel className="font-normal">
            <div className="flex flex-col space-y-1">
              <p className="text-sm font-medium text-[#303A32]">
                {user.name ?? user.username}
              </p>

              {user.email && (
                <p className="text-xs text-[#85877D]">
                  {user.email}
                </p>
              )}
            </div>
          </DropdownMenuLabel>
        </DropdownMenuGroup>

        <DropdownMenuSeparator />

        <DropdownMenuGroup>
          <form action={signOutUser}>
            <button
              type="submit"
              className="flex w-full items-center gap-2 rounded-sm px-2 py-2 text-sm text-[#303A32] outline-none transition-colors hover:bg-[#E8E8DC]"
            >
              <LogOut className="size-4" />
              Sign out
            </button>
          </form>
        </DropdownMenuGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
