import { useEffect, useState } from "react";

type Choice = "system" | "light" | "dark";
const ICONS: Record<Choice, string> = {
  light: "M8 5a3 3 0 1 0 0 6 3 3 0 0 0 0-6ZM8 1v1.6M8 13.4V15M1 8h1.6M13.4 8H15M3 3l1.2 1.2M11.8 11.8 13 13M13 3l-1.2 1.2M4.2 11.8 3 13",
  system: "M2 3h12v8H2zM6 14h4M8 11v3",
  dark: "M13.5 9.6A6 6 0 0 1 6.4 2.5 6 6 0 1 0 13.5 9.6Z",
};

const read = (): Choice => {
  try { const t = localStorage.getItem("theme"); return t === "light" || t === "dark" ? t : "system"; } catch { return "system"; }
};

export function ThemeSwitch() {
  const [choice, setChoice] = useState<Choice>(read);
  useEffect(() => {
    try { if (choice === "system") localStorage.removeItem("theme"); else localStorage.setItem("theme", choice); } catch { /* private mode */ }
    const q = matchMedia("(prefers-color-scheme: dark)");
    const apply = () => { document.documentElement.dataset.theme = choice === "system" ? (q.matches ? "dark" : "light") : choice; };
    apply();
    q.addEventListener("change", apply);
    return () => q.removeEventListener("change", apply);
  }, [choice]);
  return (
    <div role="group" aria-label="Theme" className="flex rounded-md border border-line p-0.5">
      {(["light", "system", "dark"] as const).map((c) => (
        <button key={c} aria-pressed={choice === c} aria-label={`${c[0].toUpperCase()}${c.slice(1)} theme`} title={`${c[0].toUpperCase()}${c.slice(1)} theme`} onClick={() => setChoice(c)}
          className={`rounded p-1.5 ${choice === c ? "bg-ground text-ink" : "text-soft hover:text-ink"}`}>
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={ICONS[c]} /></svg>
        </button>
      ))}
    </div>
  );
}
