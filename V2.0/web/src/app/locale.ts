export type AppLocale = "en" | "zh";

/**
 * The language of the interface: the one chosen, or before any choice the first one the browser
 * asks for, which in the desktop window is the language of Windows.
 */
export function resolveLocale(chosen: string | undefined, acceptLanguage: string | null): AppLocale {
  if (chosen === "zh" || chosen === "en") return chosen;
  return /^\s*zh\b/i.test(acceptLanguage ?? "") ? "zh" : "en";
}
