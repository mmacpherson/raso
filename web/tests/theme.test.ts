// The themes: every colour on the page is a variable, both themes define every
// variable, and the pairs that carry text or marks have the contrast they need.
import { expect, test } from "bun:test";
import { readFileSync, readdirSync } from "node:fs";
import { DARK_COLOURS, DIMMED_ALPHA, MARK_ALPHA, STALE_OPACITY } from "../src/lib/colouring";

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

// Colours written out in CSS or markup: hex, the functional notations, and named colours in
// colour-bearing declarations. `var(...)`, `transparent`, `currentcolor`, `inherit` are fine.
const NAMED = "aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue blueviolet brown burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk crimson cyan darkblue darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange darkorchid darkred darksalmon darkseagreen darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink deepskyblue dimgray dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite gold goldenrod gray green greenyellow grey honeydew hotpink indianred indigo ivory khaki lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen lightskyblue lightslategray lightslategrey lightsteelblue lightyellow lime limegreen linen magenta maroon mediumaquamarine mediumblue mediumorchid mediumpurple mediumseagreen mediumslateblue mediumspringgreen mediumturquoise mediumvioletred midnightblue mintcream mistyrose moccasin navajowhite navy oldlace olive olivedrab orange orangered orchid palegoldenrod palegreen paleturquoise palevioletred papayawhip peachpuff peru pink plum powderblue purple rebeccapurple red rosybrown royalblue saddlebrown salmon sandybrown seagreen seashell sienna silver skyblue slateblue slategray slategrey snow springgreen steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow yellowgreen".split(" ");
const COLOUR_PROPERTY = /(?:^|[;{\s"'])(color|background(?:-color)?|border(?:-(?:top|right|bottom|left))?(?:-color)?|outline(?:-color)?|fill|stroke|accent-color|caret-color|box-shadow|text-shadow|text-decoration-color|column-rule(?:-color)?)\s*:\s*([^;}"']+)/g;
export function colourLiterals(source: string): string[] {
  const found = [...(source.match(/#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color|color-mix)\(/g) ?? [])];
  for (const m of source.matchAll(COLOUR_PROPERTY)) {
    const value = m[2].replace(/var\([^)]*\)/g, "");
    for (const word of value.toLowerCase().match(/[a-z]+/g) ?? []) if (NAMED.includes(word)) found.push(`${m[1]}: ${word}`);
  }
  return found;
}

test("the guard finds colours written in every syntax, in styles and attributes", () => {
  for (const bad of ["a { color: #fff; }", "a { background: rgb(1 2 3); }", 'a { color: hsl(0 0% 0%); }', "a { fill: oklch(0.5 0.1 20); }", "a { color: white; }", "a { border: 1px solid black; }", '<p style="background:white">', "a { box-shadow: 0 0 2px red; }"])
    expect(colourLiterals(bad), bad).not.toEqual([]);
  for (const good of ["a { color: var(--text); }", "a { background: transparent; }", "a { border: 1px solid var(--line); }", "a { color: currentcolor; }"])
    expect(colourLiterals(good), good).toEqual([]);
});

test("no colour is written out outside the theme blocks, in the stylesheet, App.svelte or any component", () => {
  const afterThemes = css.slice(css.indexOf(':root[data-theme="light"]'));
  const rest = afterThemes.slice(afterThemes.indexOf("\n}") + 2);
  expect(colourLiterals(rest)).toEqual([]);
  const files = ["App.svelte", ...readdirSync(new URL("lib/components/", root)).map((f) => `lib/components/${f}`)];
  for (const f of files) expect(colourLiterals(readFileSync(new URL(f, root), "utf8")), f).toEqual([]);
});

const composite = (fg: string, bg: string, alpha: number) =>
  "#" + [1, 3, 5].map((i) => Math.round(alpha * parseInt(fg.slice(i, i + 2), 16) + (1 - alpha) * parseInt(bg.slice(i, i + 2), 16)).toString(16).padStart(2, "0")).join("");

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
    // The canvas draws points at MARK_ALPHA: the bound holds for the colour as it is seen,
    // composited over the plot background, not as written.
    for (const mark of marks.filter((m) => m !== "plot-highlight"))
      expect(contrast(composite(hexOnly(theme, mark), plot, MARK_ALPHA), plot), `${mark} drawn at ${MARK_ALPHA}`).toBeGreaterThanOrEqual(3);
    // Deliberately fainter, to recede, and so not held to 3:1, but kept to a floor of 1.5:1:
    //  - the other points while one is hovered (DIMMED_ALPHA; the hovered point and the tooltip name it);
    //  - the previous result under a running fit: the canvas alone at STALE_OPACITY, over the plot's
    //    panel. Hovering there does not dim the others as well (`dimOthers`), so the factors never stack.
    // Text (titles, footers, tooltips) is outside both and is held to its own bounds above.
    const panel = hexOnly(theme, "panel");
    for (const mark of marks.filter((m) => m !== "plot-highlight")) {
      const dimmed = composite(hexOnly(theme, mark), plot, DIMMED_ALPHA);
      expect(contrast(dimmed, plot), `${mark} while another point is hovered`).toBeGreaterThanOrEqual(1.5);
      const drawn = composite(hexOnly(theme, mark), plot, MARK_ALPHA);
      expect(contrast(composite(drawn, panel, STALE_OPACITY), composite(plot, panel, STALE_OPACITY)), `${mark} in the previous result`).toBeGreaterThanOrEqual(1.5);
    }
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

test("the previous result is dimmed by the opacity the test assumes", () => {
  const stale = css.slice(css.indexOf(".plots.stale"));
  const rule = stale.slice(0, stale.indexOf("}"));
  expect(rule.split("{")[0]).toContain("canvas"); // the marks, not the whole plot with its text
  expect(rule).toContain(`opacity: ${STALE_OPACITY}`);
  // The plot is told not to dim the other points as well.
  expect(readFileSync(new URL("App.svelte", root), "utf8")).toContain("dimOthers={!(stale || busy)}");
});
