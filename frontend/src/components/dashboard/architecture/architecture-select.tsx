
"use client";

import { useEffect, useId, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

interface SelectOption {
  value: string;
  label: string;
}

interface ArchitectureSelectProps {
  value: string;
  onChange: (value: string) => void;
  options: SelectOption[];
  className?: string;
  placeholder?: string;
  ariaLabel?: string;
}

export function ArchitectureSelect({
  value,
  onChange,
  options,
  className = "",
  placeholder = "Select an option",
  ariaLabel = "Filter options",
}: ArchitectureSelectProps) {
  const [open, setOpen] = useState(false);
  const [focused, setFocused] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const listId = useId();

  const selected = options.find(
    (option) => option.value === value
  );

  useEffect(() => {
    function handleOutsideClick(event: MouseEvent) {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setOpen(false);
      }
    }

    document.addEventListener("mousedown", handleOutsideClick);

    return () => {
      document.removeEventListener(
        "mousedown",
        handleOutsideClick
      );
    };
  }, []);

  function selectOption(option: SelectOption) {
    onChange(option.value);
    setOpen(false);
    triggerRef.current?.focus();
  }

  function toggleMenu() {
    setFocused(
      Math.max(0, options.findIndex((o) => o.value === value))
    );
    setOpen(!open);
  }

  return (
    <div
      ref={containerRef}
      className={`relative min-w-[150px] ${className}`}
    >
      <button
        ref={triggerRef}
        type="button"
        role="combobox"
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-controls={listId}
        aria-haspopup="listbox"
        aria-activedescendant={
          open && options.length
            ? `${listId}-${focused}`
            : undefined
        }
        onClick={toggleMenu}
        onBlur={(event) => {
          if (
            !containerRef.current?.contains(event.relatedTarget)
          ) {
            setOpen(false);
          }
        }}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            setOpen(false);
          }

          if (
            event.key === "ArrowDown" ||
            event.key === "ArrowUp"
          ) {
            event.preventDefault();

            if (!options.length) return;

            if (!open) {
              toggleMenu();
              return;
            }

            setFocused((current) =>
              event.key === "ArrowDown"
                ? Math.min(current + 1, options.length - 1)
                : Math.max(current - 1, 0)
            );
          }

          if (
            open &&
            (event.key === "Enter" || event.key === " ")
          ) {
            event.preventDefault();

            if (options[focused]) {
              selectOption(options[focused]);
            }
          }
        }}
        className="
          flex min-h-10 w-full items-center
          justify-between gap-3 rounded-xl
          border border-[#526B50]
          bg-[#40583E] px-4 py-2.5
          text-sm font-semibold text-[#FFFEFA]
          shadow-sm outline-none
          transition-colors duration-200
          hover:bg-[#526B50]
          focus-visible:ring-2
          focus-visible:ring-[#A8BA9D]
          focus-visible:ring-offset-2
        "
      >
        <span className="truncate">
          {selected?.label || placeholder}
        </span>

        <ChevronDown
          className={`size-4 shrink-0 transition-transform duration-200 ${
            open ? "rotate-180" : ""
          }`}
        />
      </button>

      {open && (
        <div
          id={listId}
          role="listbox"
          aria-label={ariaLabel}
          className="
            absolute left-0 top-full z-[100]
            mt-2 max-h-64 w-full min-w-max
            overflow-y-auto rounded-xl
            border border-[#B7C8AD]
            bg-[#F8F5EB] p-1.5
            shadow-[0_10px_30px_rgba(48,72,49,0.18)]
          "
        >
          {options.map((option, index) => {
            const isSelected = option.value === value;

            return (
              <div
                key={option.value}
                id={`${listId}-${index}`}
                role="option"
                aria-selected={isSelected}
                onMouseDown={(event) =>
                  event.preventDefault()
                }
                onMouseEnter={() => setFocused(index)}
                onClick={() => selectOption(option)}
                className={`
                  flex cursor-pointer select-none
                  items-center justify-between gap-4
                  rounded-lg px-3 py-2.5
                  text-sm transition-colors duration-150
                  ${
                    isSelected
                      ? "bg-[#C8DBB9] font-semibold text-[#304831]"
                      : focused === index
                      ? "bg-[#E5EDDE] text-[#304831]"
                      : "text-[#40583E] hover:bg-[#E5EDDE]"
                  }
                `}
              >
                <span>{option.label}</span>

                {isSelected && (
                  <Check className="size-4 shrink-0 text-[#40583E]" />
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
