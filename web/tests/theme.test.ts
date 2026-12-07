// The themes: every colour on the page is a variable, both themes define every
// variable, and the pairs that carry text or marks have the contrast they need.
import { expect, test } from "bun:test";
import { readFileSync, readdirSync } from "node:fs";
import { DARK_COLOURS } from "../src/lib/colouring";

const root = new URL("../src/", import.meta.url);
const css = readFileSync(new URL("app.css", root), "utf8");

function block(selector: string): Record<string, string> {
  const start = css.indexOf(selector);
  expect(start, selector).toBeGreaterThanOrEqual(0);
  const body = css.slice(css.indexOf("{", start) + 1, css.indexOf("\n}", start));
  return Object.fromEntries([...body.matchAll(/--([\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]));
}
const dark = block(':root[data-theme="dark"]');
const light = block(':root[data-theme="light"]');

function luminance(hex: string) {
  const h = hex.replace("#", "");
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
const contrast = (a: string, b: string) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};

test("both themes define the same variables", () => {
  expect(Object.keys(light).sort()).toEqual(Object.keys(dark).sort());
  // Every variable the page uses is defined.
  const defined = new Set(Object.keys(dark));
  const files = [new URL("app.css", root), ...readdirSync(new URL("lib/components/", root)).map((f) => new URL(`lib/components/${f}`, root)), new URL("App.svelte", root), new URL("lib/colouring.ts", root)];
  for (const file of files)
    for (const m of readFileSync(file, "utf8").matchAll(/var\(--([\w-]+)/g))
      // `var(--grad-${i}` in a template is checked by the lists of marks below.
      expect(m[1].endsWith("-") || defined.has(m[1]), `${file.pathname}: --${m[1]}`).toBe(true);
});

test("no colour is written out outside the theme blocks", () => {
  const afterThemes = css.slice(css.indexOf(':root[data-theme="light"]'));
  const rest = afterThemes.slice(afterThemes.indexOf("\n}") + 2);
  expect(rest.match(/#[0-9a-fA-F]{3,8}\b|rgba?\(/g) ?? []).toEqual([]);
  for (const f of readdirSync(new URL("lib/components/", root))) {
    const source = readFileSync(new URL(`lib/components/${f}`, root), "utf8");
    expect(source.match(/#[0-9a-fA-F]{3,8}\b|rgba?\(/g) ?? [], f).toEqual([]);
  }
});

const hexOnly = (theme: Record<string, string>, name: string) => {
  const v = theme[name];
  expect(v, name).toMatch(/^#[0-9a-fA-F]{6}$/);
  return v;
};

for (const [name, theme] of [["dark", dark], ["light", light]] as const) {
  test(`${name}: text has contrast on the surfaces it sits on`, () => {
    const surfaces = ["bg", "panel", "bg-deep"];
    for (const text of ["text", "text-soft", "text-strong", "muted", "muted-2", "faint", "accent"])
      for (const surface of surfaces)
        expect(contrast(hexOnly(theme, text), hexOnly(theme, surface)), `${text} on ${surface}`).toBeGreaterThanOrEqual(4.5);
    expect(contrast(hexOnly(theme, "muted"), hexOnly(theme, "panel-2")), "muted on panel-2").toBeGreaterThanOrEqual(4.5);
    expect(contrast(hexOnly(theme, "on-accent"), hexOnly(theme, "accent")), "on-accent on accent").toBeGreaterThanOrEqual(4.5);
    expect(contrast(hexOnly(theme, "warn"), hexOnly(theme, "bg")), "warn on bg").toBeGreaterThanOrEqual(4.5);
    expect(contrast(hexOnly(theme, "warn-text"), hexOnly(theme, "warn-bg")), "warning text").toBeGreaterThanOrEqual(4.5);
    // The line and bar shown once a fit passes its estimate sit on the controls' panel.
    for (const ground of ["panel", "panel-2", "bg"]) {
      expect(contrast(hexOnly(theme, "warn-text"), hexOnly(theme, ground)), `warn text on ${ground}`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(hexOnly(theme, "warn"), hexOnly(theme, ground)), `warn bar on ${ground}`).toBeGreaterThanOrEqual(3);
    }
    expect(contrast(hexOnly(theme, "error-text"), hexOnly(theme, "error-bg")), "error text").toBeGreaterThanOrEqual(4.5);
    expect(contrast(hexOnly(theme, "plot-tooltip-text"), hexOnly(theme, "plot-tooltip-bg")), "tooltip").toBeGreaterThanOrEqual(4.5);
  });

  test(`${name}: the focus ring, the plot's marks and its gradient are visible against their backgrounds`, () => {
    // The focus ring is the accent on the page; marks need 3:1 (WCAG non-text contrast).
    for (const surface of ["bg", "panel", "bg-deep"])
      expect(contrast(hexOnly(theme, "accent"), hexOnly(theme, surface)), `focus ring on ${surface}`).toBeGreaterThanOrEqual(3);
    const plot = hexOnly(theme, "plot-bg");
    const marks = [...Array.from({ length: 10 }, (_, i) => `cat-${i}`), "noise", "plot-highlight", ...Array.from({ length: 5 }, (_, i) => `grad-${i}`)];
    for (const mark of marks) expect(contrast(hexOnly(theme, mark), plot), `${mark} on the plot`).toBeGreaterThanOrEqual(3);
    // The gradient's order reads as lightness too: strictly lighter (dark theme) or darker (light theme)... in step.
    const lightness = Array.from({ length: 5 }, (_, i) => luminance(hexOnly(theme, `grad-${i}`)));
    for (let i = 1; i < 5; i++) expect(lightness[i], `grad-${i}`).toBeGreaterThan(lightness[i - 1] + 0.01);
  });
}

test("the dark colors the plot falls back on (tests, no page) are the dark theme's", () => {
  expect(DARK_COLOURS.categories).toEqual(Array.from({ length: 10 }, (_, i) => dark[`cat-${i}`]));
  expect(DARK_COLOURS.gradient).toEqual(Array.from({ length: 5 }, (_, i) => dark[`grad-${i}`]));
  expect([DARK_COLOURS.noise, DARK_COLOURS.background, DARK_COLOURS.highlight]).toEqual([dark.noise, dark["plot-bg"], dark["plot-highlight"]]);
});
