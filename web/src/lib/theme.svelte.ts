/**
 * The color theme: the system's preference unless the visitor has chosen one,
 * and the choice is remembered. The page's first paint is themed by a small
 * script in index.html, so there is no flash of the other theme; this module
 * keeps the page in step afterwards and lets the toggle change it.
 */
export type Choice = "system" | "light" | "dark";
export type Resolved = "light" | "dark";

const KEY = "raso-theme";

export const theme = $state<{ choice: Choice; resolved: Resolved }>({ choice: "system", resolved: "dark" });

const systemQuery = () => (typeof matchMedia === "function" ? matchMedia("(prefers-color-scheme: light)") : null);
const systemTheme = (): Resolved => (systemQuery()?.matches ? "light" : "dark");

function stored(): Choice {
  try {
    const value = localStorage.getItem(KEY);
    return value === "light" || value === "dark" ? value : "system";
  } catch {
    return "system";
  }
}

function apply() {
  const resolved = theme.choice === "system" ? systemTheme() : theme.choice;
  // The page's variables first, then the state the plot redraws on.
  if (document.documentElement.dataset.theme !== resolved) document.documentElement.dataset.theme = resolved;
  theme.resolved = resolved;
}

/** Read the stored choice and follow the system while none is stored. */
export function initTheme() {
  theme.choice = stored();
  apply();
  systemQuery()?.addEventListener("change", () => {
    if (theme.choice === "system") apply();
  });
}

export function setChoice(choice: Choice) {
  theme.choice = choice;
  try {
    if (choice === "system") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, choice);
  } catch {
    // Storage may be blocked; the choice then lasts for this visit.
  }
  apply();
}

/** The order the toggle steps through. */
export const NEXT: Record<Choice, Choice> = { system: "light", light: "dark", dark: "system" };
