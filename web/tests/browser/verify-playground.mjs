// How this test waits. A wait is on the page's state (a status line, a button, a count of
// workers, an element) or on a clock that the test pauses and moves itself (page.clock); never
// on elapsed real time. No assertion depends on how fast a probe or a fit runs, because the
// runner's load changes between one and the other: assert what the page does, and report
// timings without asserting them. When a step has to be waited for, wait for its end state
// with a generous bound and print the page's state if the bound is hit (expectToAsk, diagnose).
// Fixed sleeps below are only for "nothing happens" checks and are named as such.
import { chromium } from "playwright";
import { parquetWriteBuffer } from "hyparquet-writer";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
const web = fileURLToPath(new URL("../..", import.meta.url));
const base = process.env.PLAYGROUND_URL ?? "http://127.0.0.1:5199/raso/";
const controls = JSON.parse(
  await readFile(new URL("../support/controls.json", import.meta.url), "utf8"),
);
const output = process.env.SCREENSHOT_DIR ?? "/tmp/raso-playground-browser";
await mkdir(output, { recursive: true });
const csv =
  'id,x,y,z\n"alpha, one",0,0,1\nbeta,0.1,0.2,1\ngamma,0.3,-0.1,1\ndelta,10,9,2\nepsilon,10.1,9.2,2\nzeta,9.9,8.8,2\nmissing,,5,2\nnonfinite,Infinity,1,2\n';
const parquet = parquetWriteBuffer({
  codec: "SNAPPY",
  columnData: [
    {
      name: "id",
      data: ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"],
    },
    { name: "x", data: [0, 0.1, 0.3, 10, 10.1, 9.9], type: "DOUBLE" },
    { name: "y", data: [0, 0.2, -0.1, 9, 9.2, 8.8], type: "DOUBLE" },
    { name: "z", data: [1, 1, 1, 2, 2, 2], type: "DOUBLE" },
  ],
});
await writeFile(`${output}/fixture.parquet`, Buffer.from(parquet));
// Without PLAYGROUND_URL, serve the built app (`bun run build`) for this run.
// --strictPort makes a stale server on the port an error, not a silent target.
let server;
if (!process.env.PLAYGROUND_URL) {
  server = spawn(
    `${web}/node_modules/.bin/vite`,
    ["preview", "--host", "127.0.0.1", "--port", "5199", "--strictPort"],
    { cwd: web, stdio: ["ignore", "ignore", "inherit"] },
  );
  for (let attempt = 0; ; attempt++) {
    assert.equal(server.exitCode, null, "the preview server exited");
    try {
      if ((await fetch(base)).ok) break;
    } catch {}
    assert.ok(attempt < 150, `no preview server at ${base}`);
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  process.on("exit", () => server.kill());
}
const browser = await chromium.launch({
  headless: true,
  ...(process.env.CHROMIUM_PATH
    ? { executablePath: process.env.CHROMIUM_PATH }
    : {}),
  args: ["--no-sandbox"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1100 }, colorScheme: "dark" });
const errors = [],
  external = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("request", (r) => {
  if (
    !r.url().startsWith(new URL(base).origin) &&
    !r.url().startsWith("blob:") &&
    !r.url().startsWith("data:")
  )
    external.push(r.url());
});
// A fast fit runs by itself after a change; a slow one waits for the Run button.
const runButton = () =>
  page.getByRole("button", { name: /^Run (comparison|projection)/ });
async function finish() {
  await page.waitForFunction(
    () => document.querySelector("[role=status]")?.textContent === "Finished",
    {},
    { timeout: 60000 },
  );
  assert.equal(await page.getByRole("alert").count(), 0);
}
// Settings sit in a collapsed section under each method; open it to type in them.
async function openSettings(picker) {
  const details = page
    .locator(".control-card")
    .filter({ has: page.getByLabel(picker, { exact: true }) })
    .locator("details.settings");
  if ((await details.count()) && !(await details.evaluate((e) => e.open)))
    await details.locator("summary").click();
}
async function run() {
  if (await runButton().isVisible()) await runButton().click();
  await finish();
}
async function overflow() {
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth > innerWidth,
    ),
    false,
  );
}
// Count the workers the page starts, and optionally delay the reading of a file,
// to check scheduling that depends on timing without replacing any computation.
await page.addInitScript(() => {
  window.__workers = 0;
  window.__estimates = [];
  window.__withhold = false;
  window.__held = [];
  window.__delayParse = 0;
  const Original = window.Worker;
  window.Worker = class extends Original {
    constructor(...args) {
      super(...args);
      window.__workers++;
      this.addEventListener("message", (e) => {
        if (e.data && e.data.kind === "estimate") window.__estimates.push(e.data.ms);
      });
    }
    // Estimate replies can be held back, to see what the page does while the probe says nothing.
    set onmessage(handler) {
      super.onmessage = handler
        ? (e) => {
            if (window.__withhold && e.data && e.data.kind === "estimate") window.__held.push(() => handler(e));
            else handler(e);
          }
        : handler;
    }
    get onmessage() {
      return super.onmessage;
    }
    postMessage(message, ...rest) {
      if (message && message.kind === "parse" && window.__delayParse) {
        const delay = window.__delayParse;
        setTimeout(() => super.postMessage(message, ...rest), delay);
        return;
      }
      return super.postMessage(message, ...rest);
    }
  };
});
const workers = () => page.evaluate(() => window.__workers);
// What a failure needs to explain itself: the page's words, the estimates its workers
// returned, and how many workers it started.
const diagnose = () =>
  page.evaluate(() => ({
    status: document.querySelector("[role=status]")?.textContent ?? null,
    runArea: document.querySelector(".run-area")?.innerText ?? null,
    title: document.querySelector(".titlebar")?.innerText ?? null,
    estimates: window.__estimates,
    workers: window.__workers,
  }));
// Waits for the timing probe to end (the status line stops saying it is timing), then
// requires the Run button: the page's rule is that a slow fit asks, and it asks with a
// time when the estimate is worth showing. No wall time is assumed beyond a generous bound.
async function expectToAsk(what) {
  try {
    await page.waitForFunction(
      () => !/Timing a sample/.test(document.querySelector(".run-area")?.innerText ?? ""),
      {},
      { timeout: 180000 },
    );
    const button = page.getByRole("button", { name: /^Run (projection|comparison)/ });
    await button.waitFor({ state: "visible", timeout: 10000 });
    return button;
  } catch (e) {
    throw new Error(`${what}: the page did not ask to run: ${JSON.stringify(await diagnose())}\n${e.message}`);
  }
}
const cancelButton = () => page.getByRole("button", { name: "Cancel", exact: true });
try {
  await page.goto(base);
  await finish();
  // The first view: one plot, UMAP colored by the blobs' own groups, with what to look for.
  assert.equal(await page.locator("canvas").count(), 1);
  assert.equal(await page.getByLabel("Projection", { exact: true }).inputValue(), "umap");
  assert.equal(
    await page.getByLabel("Color by", { exact: true }).inputValue(),
    "truth",
  );
  assert.match(await page.getByTestId("expect").innerText(), /Five separate islands/);
  // The theme: the system's preference until a choice is made; the toggle steps system,
  // light, dark; the choice is remembered; the plot is drawn in the theme's colors.
  const theme = () => page.locator("html").getAttribute("data-theme");
  const toggle = page.getByRole("button", { name: /^Color theme:/ });
  const corner = () =>
    page.locator("canvas").first().evaluate((c) => {
      const px = c.getContext("2d").getImageData(2, 2, 1, 1).data;
      return [px[0], px[1], px[2]];
    });
  assert.equal(await theme(), "dark");
  assert.deepEqual(await corner(), [17, 25, 27]);
  assert.match(await toggle.getAttribute("aria-label"), /system \(dark\)\. Switch to light/);
  await page.emulateMedia({ colorScheme: "light" });
  await page.waitForFunction(() => document.documentElement.dataset.theme === "light");
  assert.deepEqual(await corner(), [255, 255, 255]);
  await page.emulateMedia({ colorScheme: "dark" });
  await page.waitForFunction(() => document.documentElement.dataset.theme === "dark");
  await toggle.focus();
  await page.keyboard.press("Enter"); // system -> light, from the keyboard
  assert.equal(await theme(), "light");
  assert.match(await toggle.getAttribute("aria-label"), /Color theme: light\. Switch to dark/);
  assert.equal(await page.evaluate(() => localStorage.getItem("raso-theme")), "light");
  assert.notEqual(await toggle.evaluate((el) => getComputedStyle(el).outlineStyle), "none", "the focus ring shows");
  await page.reload();
  await finish();
  assert.equal(await theme(), "light"); // remembered, though the system says dark
  await page.keyboard.press("Tab").catch(() => {});
  await toggle.focus();
  await page.keyboard.press("Space"); // light -> dark
  assert.equal(await theme(), "dark");
  await page.keyboard.press("Space"); // dark -> system
  assert.equal(await page.evaluate(() => localStorage.getItem("raso-theme")), null);
  assert.match(await toggle.getAttribute("aria-label"), /system \(dark\)/);
  assert.deepEqual(await corner(), [17, 25, 27]);
  // Typing: an empty field waits quietly, a valid value runs by itself, and the
  // reroll button draws again with a new seed.
  await openSettings("Projection");
  const iterations = page.getByLabel("Projection iterations");
  await iterations.fill("");
  await page.waitForFunction(() =>
    /Iterations must be a whole number/.test(document.querySelector("[role=status]")?.textContent ?? ""),
  );
  assert.equal(await page.getByRole("alert").count(), 0);
  await iterations.fill("120");
  await finish();
  const seed = page.getByLabel("Projection seed", { exact: true });
  const before = await seed.inputValue();
  await page.getByRole("button", { name: /draw again with a new seed/i }).click();
  await finish();
  assert.notEqual(await seed.inputValue(), before);
  assert.match(await page.locator(".titlebar small").innerText(), new RegExp(`seed ${await seed.inputValue()}`));
  // A clustering that finds no group, or one, says so in words under the plot.
  const colorBy = page.getByLabel("Color by", { exact: true });
  await colorBy.selectOption("dbscan");
  await finish();
  assert.match(await page.getByTestId("grouping-note").innerText(), /DBSCAN found no groups: every point is noise/);
  // An emptied field is named and nothing runs with a default in its place.
  await colorBy.selectOption("kmeans");
  await finish();
  await openSettings("Color by");
  await page.getByLabel("Iteration limit", { exact: true }).fill("");
  await page.waitForFunction(() =>
    /Iteration limit must be a whole number/.test(document.querySelector("[role=status]")?.textContent ?? ""),
  );
  const startedBefore = await workers();
  await page.waitForTimeout(1200);
  assert.equal(await workers(), startedBefore);
  assert.equal(await cancelButton().count(), 0);
  await page.getByLabel("Iteration limit", { exact: true }).fill("300");
  await finish();
  await colorBy.selectOption("truth");
  assert.equal(await page.getByTestId("grouping-note").count(), 0);
  // Changing a setting stops a fit that no longer applies, even when nothing new starts.
  await iterations.fill("200000");
  await cancelButton().waitFor();
  await iterations.fill("");
  await cancelButton().waitFor({ state: "detached" });
  await page.waitForFunction(() =>
    /Iterations must be a whole number/.test(document.querySelector("[role=status]")?.textContent ?? ""),
  );
  // Going back to the settings on the page stops the fit too, and nothing runs again.
  await iterations.fill("200000");
  await cancelButton().waitFor();
  await iterations.fill("120");
  await cancelButton().waitFor({ state: "detached" });
  await page.waitForFunction(() => document.querySelector("[role=status]")?.textContent === "Finished");
  // Recoloring never restarts or repeats a fit that is running: switching from a
  // clustering to a plain coloring leaves the same fit going.
  await page.getByLabel("Color by", { exact: true }).selectOption("hdbscan");
  await finish();
  await iterations.fill("200000");
  await cancelButton().waitFor();
  const startedBeforeRecolor = await workers();
  await page.getByLabel("Color by", { exact: true }).selectOption("none");
  await page.waitForTimeout(1200);
  assert.equal(await workers(), startedBeforeRecolor);
  await cancelButton().waitFor();
  await cancelButton().click();
  await page.waitForTimeout(800);
  assert.equal(await workers(), startedBeforeRecolor);
  assert.equal(await cancelButton().count(), 0);
  await iterations.fill("120");
  await finish();
  await page.getByLabel("Color by", { exact: true }).selectOption("truth");
  // Cancel leaves a state that can be retried: the Run button comes back.
  await iterations.fill("200001");
  await cancelButton().waitFor();
  await cancelButton().click();
  await cancelButton().waitFor({ state: "detached" });
  assert.match(await page.getByRole("status").innerText(), /Cancelled\. Run to try again/);
  await runButton().click();
  await cancelButton().waitFor();
  await cancelButton().click();
  await iterations.fill("120");
  await finish();
  // A value that is no longer in use cannot fail a fit: an emptied seed of a method
  // that was then replaced by one without a seed, and an emptied sample seed with
  // sampling turned off.
  const seedField = page.getByLabel("Projection seed", { exact: true });
  await seedField.fill("");
  await page.waitForFunction(() =>
    /Seed must be a whole number/.test(document.querySelector("[role=status]")?.textContent ?? ""),
  );
  await page.getByLabel("Projection", { exact: true }).selectOption("pca");
  await finish();
  assert.equal(await page.getByRole("alert").count(), 0);
  await page.getByLabel("Projection", { exact: true }).selectOption("umap");
  await openSettings("Projection");
  await seedField.fill("42");
  await finish();
  await page.locator(".data-options summary").click();
  await page.getByLabel("Seeded random subsample", { exact: true }).check();
  await page.getByLabel("Sample seed", { exact: true }).fill("");
  await page.getByLabel("Seeded random subsample", { exact: true }).uncheck();
  await finish();
  assert.equal(await page.getByRole("alert").count(), 0);
  // Turning sampling back on brings the emptied seed back into use, and it is named.
  await page.getByLabel("Seeded random subsample", { exact: true }).check();
  await page.waitForFunction(() =>
    /Seed must be a whole number/.test(document.querySelector("[role=status]")?.textContent ?? ""),
  );
  await page.getByLabel("Sample seed", { exact: true }).fill("42");
  await finish();
  await page.getByLabel("Seeded random subsample", { exact: true }).uncheck();
  await finish();
  await page.locator(".data-options summary").click();
  // The caption holds only for the preset's own settings: it was gone at 120 iterations.
  assert.equal(await page.getByTestId("expect").count(), 0);
  await iterations.fill("250");
  await finish();
  assert.match(await page.getByTestId("expect").innerText(), /Five separate islands/);
  await page.getByRole("button", { name: "Compare two methods", exact: true }).click();
  await run();
  assert.equal(await page.locator("canvas").count(), 2);
  assert.equal(await page.getByLabel("Projection B", { exact: true }).inputValue(), "pca");
  assert.match(await page.getByTestId("expect").innerText(), /PCA shows the groups too/);
  await overflow();
  await page.screenshot({
    path: `${output}/desktop-compare.png`,
    fullPage: true,
  });
  assert.equal(
    await page
      .getByLabel("Projection A", { exact: true })
      .locator("option")
      .count(),
    10,
  );
  assert.equal(
    await page
      .getByLabel("Color by", { exact: true })
      .locator("option")
      .count(),
    7,
  );
  // The dataset's own truth recolors the points without a new fit, and shows its legend.
  const coloring = page.getByLabel("Color by", { exact: true });
  await coloring.selectOption("truth");
  await page.getByLabel("Color legend", { exact: true }).waitFor();
  assert.equal(await page.locator("[role=status]").innerText(), "Finished");
  assert.match(
    await page.locator(".result-summary").innerText(),
    /Colored by: the dataset's own groups/,
  );
  await coloring.selectOption("none");
  assert.equal(await page.getByLabel("Color legend", { exact: true }).count(), 0);
  await page
    .getByRole("button", { name: "Single method", exact: true })
    .click();
  await run();
  assert.equal(await page.locator("canvas").count(), 1);
  assert.equal(
    await page
      .getByLabel("Projection", { exact: true })
      .locator("option")
      .count(),
    10,
  );
  assert.ok((await page.locator("canvas").boundingBox()).height >= 500);
  // A change waiting for its pause must not end the reading of a file that follows it.
  await page.evaluate(() => (window.__delayParse = 1500));
  await page.getByRole("button", { name: "Compare two methods", exact: true }).click();
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({
      name: "sample.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(csv),
    });
  await page.waitForFunction(() =>
    document
      .querySelector("[role=status]")
      ?.textContent?.startsWith("Loaded sample.csv"),
  );
  await page.evaluate(() => (window.__delayParse = 0));
  assert.match(await page.locator(".table-overview").innerText(), /sample\.csv/);
  await page.getByRole("button", { name: "Single method", exact: true }).click();
  // An uploaded table has no truth to color by.
  assert.equal(
    await page
      .getByLabel("Color by", { exact: true })
      .locator("option")
      .count(),
    6,
  );
  // What an opened file gets: the columns used and left out, rows left out, and
  // standardization on by default.
  const notes = page.getByLabel("About this table", { exact: true });
  assert.match(await notes.innerText(), /Using 3 of 4 columns: x, y, z\./);
  assert.match(await notes.innerText(), /Left out: id \(used to name the points\)/);
  assert.match(await notes.innerText(), /2 of 8 rows are left out/);
  assert.match(await notes.innerText(), /Standardized: each column that varies is rescaled/);
  await page.locator(".data-options summary").click();
  assert.equal(
    await page.getByLabel("Point label / ID", { exact: true }).inputValue(),
    "0",
  );
  assert.equal(
    await page.getByLabel("Standardize features (z-score)", { exact: true }).isChecked(),
    true,
  );
  await page
    .getByLabel("Standardize features (z-score)", { exact: true })
    .check();
  await page.getByLabel("Feature z", { exact: true }).uncheck();
  await run();
  assert.match(
    await page.locator(".result-summary").innerText(),
    /6 plotted rows/,
  );
  assert.match(
    await page.locator(".result-summary").innerText(),
    /2 incomplete rows dropped/,
  );
  assert.match(
    await page.locator(".result-summary").innerText(),
    /2 features · standardized/,
  );
  assert.match(await page.locator(".reminder").innerText(), /not proof of a group/);
  // DBSCAN's radius is suggested from the data, and the suggestion can be used.
  await page.getByLabel("Color by", { exact: true }).selectOption("dbscan");
  const hint = page.getByRole("button", { name: /^\d/ }).first();
  const suggestion = await hint.innerText();
  const suggestionHint = page.locator(".control-card .hint").filter({ hasText: "Suggested radius" });
  assert.match(await suggestionHint.innerText(), /euclidean distance: [\d.]+\. At it, 95% of \d+ sampled points/);
  await hint.click();
  await openSettings("Color by");
  assert.equal(await page.getByLabel("DBSCAN radius", { exact: true }).inputValue(), suggestion);
  // The suggestion follows the distance chosen for DBSCAN.
  await page.getByLabel("Cluster distance", { exact: true }).selectOption("manhattan");
  assert.match(await suggestionHint.innerText(), /manhattan distance/);
  await page.getByLabel("Cluster distance", { exact: true }).selectOption("euclidean");
  await page.getByLabel("Color by", { exact: true }).selectOption("none");
  await finish();
  // Find a visible colored point using canvas pixels, then inspect its real label.
  const point = await page.locator("canvas").evaluate((c) => {
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height);
    for (let y = 15; y < c.height - 15; y++)
      for (let x = 15; x < c.width - 15; x++) {
        const i = (y * c.width + x) * 4;
        if (d.data[i + 2] > 120 && d.data[i + 1] > 90 && d.data[i] < 130)
          return {
            x: (x * c.clientWidth) / c.width,
            y: (y * c.clientHeight) / c.height,
          };
      }
    return null;
  });
  assert.ok(point);
  await page.locator("canvas").hover({ position: point });
  assert.ok(await page.locator(".tooltip").count());
  assert.match(await page.locator(".point-info").innerText(), /Source row/);
  await page.screenshot({
    path: `${output}/desktop-single-csv.png`,
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await overflow();
  await page.screenshot({
    path: `${output}/mobile-single-csv.png`,
    fullPage: true,
  });
  // On a phone the controls are a sheet over the plot: closed, it shows the method
  // and its settings in one line and the plot is in view; open, it holds the controls.
  const dataset390 = page.locator('select[aria-label="Dataset"]');
  assert.equal(await dataset390.isVisible(), false);
  assert.match(await page.locator(".sheet-toggle").innerText(), /sample\.csv/);
  assert.equal(await page.locator("canvas").isVisible(), true);
  await page.getByRole("button", { name: "Open the controls" }).click();
  assert.equal(await dataset390.isVisible(), true);
  await page.screenshot({ path: `${output}/mobile-sheet-open.png` });
  // The sheet scrolls inside itself: wheeling over it brings the last control into
  // view above the pinned run area, where it can be operated; the page stays put.
  const body = await page.locator(".controls-body").boundingBox();
  const scrolledBefore = await page.evaluate(() => window.scrollY);
  await page.mouse.move(body.x + body.width / 2, body.y + body.height / 2);
  await page.mouse.wheel(0, 4000);
  await page.waitForTimeout(300);
  const last = page.getByLabel("Color by", { exact: true });
  await last.click({ trial: true });
  assert.equal(await page.evaluate(() => window.scrollY), scrolledBefore);
  const fits = (locator) =>
    locator.evaluate((el) => {
      const r = el.getBoundingClientRect();
      const area = document.querySelector(".controls-body").getBoundingClientRect();
      return r.top >= area.top && r.bottom <= area.bottom;
    });
  assert.equal(await fits(last), true);
  await last.selectOption("none");
  // From the keyboard: focusing the first control and the last each scrolls it into view.
  await dataset390.focus();
  assert.equal(await fits(dataset390), true);
  await last.focus();
  assert.equal(await fits(last), true);
  // Escape closes the sheet and returns focus to its toggle.
  await page.keyboard.press("Escape");
  assert.equal(await dataset390.isVisible(), false);
  assert.equal(await page.evaluate(() => document.activeElement?.className), "sheet-toggle");
  await page.getByRole("button", { name: "Open the controls" }).click();
  await page.getByRole("button", { name: "Close the controls" }).click();
  assert.equal(await dataset390.isVisible(), false);
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page
    .getByRole("button", { name: "Compare two methods", exact: true })
    .click();
  await page.getByLabel("Projection B", { exact: true }).selectOption("svd");
  for (const m of ["hdbscan", "kmeans", "dbscan", "agglomerative", "gmm"]) {
    await page.getByLabel("Color by", { exact: true }).selectOption(m);
    await openSettings("Color by");
    if (["kmeans", "agglomerative", "gmm"].includes(m))
      await page.getByLabel("Cluster count", { exact: true }).fill("2");
    if (m === "hdbscan")
      await page.getByLabel("Minimum cluster size", { exact: true }).fill("2");
    await run();
    assert.equal(await page.locator("canvas").count(), 2);
  }
  await page
    .getByLabel("Color by", { exact: true })
    .selectOption("none");
  // Actual drag-and-drop uses a real File and the same local parser.
  const transfer = await page.evaluateHandle(
    (bytes) => {
      const t = new DataTransfer();
      t.items.add(
        new File([new Uint8Array(bytes)], "local.parquet", {
          type: "application/octet-stream",
        }),
      );
      return t;
    },
    [...new Uint8Array(parquet)],
  );
  await page
    .getByRole("region", { name: "File drop area", exact: true })
    .dispatchEvent("drop", { dataTransfer: transfer });
  await page.waitForFunction(() =>
    document
      .querySelector("[role=status]")
      ?.textContent?.startsWith("Loaded local.parquet"),
  );
  await run();
  assert.match(
    await page.locator(".result-summary").innerText(),
    /6 plotted rows/,
  );
  const shared = await page
    .locator("canvas")
    .first()
    .evaluate((c) => {
      const d = c.getContext("2d").getImageData(0, 0, c.width, c.height);
      for (let y = 15; y < c.height - 15; y++)
        for (let x = 15; x < c.width - 15; x++) {
          const i = (y * c.width + x) * 4;
          if (d.data[i + 2] > 120 && d.data[i + 1] > 90 && d.data[i] < 130)
            return {
              x: (x * c.clientWidth) / c.width,
              y: (y * c.clientHeight) / c.height,
            };
        }
      return null;
    });
  await page.locator("canvas").first().hover({ position: shared });
  assert.equal(await page.locator(".tooltip").count(), 2);
  assert.match(
    await page.locator(".point-info").innerText(),
    /Alpha|Beta|Gamma|Delta|Epsilon|Zeta/,
  );
  await page.setViewportSize({ width: 390, height: 844 });
  await overflow();
  await page.screenshot({
    path: `${output}/mobile-compare-parquet.png`,
    fullPage: true,
  });
  // The mode switch is in the sheet on a phone.
  await page.getByRole("button", { name: "Open the controls" }).click();
  await page
    .getByRole("button", { name: "Single method", exact: true })
    .click();
  await page.getByRole("button", { name: "Close the controls" }).click();
  await run();
  await overflow();
  await page.screenshot({
    path: `${output}/mobile-single-parquet.png`,
    fullPage: true,
  });
  // Large data uses all rows with a linear method; no hidden 2K truncation.
  await page.setViewportSize({ width: 1440, height: 1100 });
  const large =
    "id,x,y\n" +
    Array.from(
      { length: 20000 },
      (_, i) => `row-${i},${Math.sin(i / 30)},${i / 20000}`,
    ).join("\n");
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({
      name: "large.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(large),
    });
  await page.waitForFunction(() =>
    document
      .querySelector("[role=status]")
      ?.textContent?.startsWith("Loaded large.csv"),
  );
  await run();
  assert.match(
    await page.locator(".result-summary").innerText(),
    /20,000 plotted rows/,
  );
  assert.equal(await page.locator(".advisory").count(), 0);
  await page.getByLabel("Seeded random subsample", { exact: true }).check();
  await page.getByLabel("Sample rows", { exact: true }).fill("6000");
  await page.getByLabel("Projection", { exact: true }).selectOption("mds");
  assert.equal(await page.locator(".advisory").count(), 1);
  assert.equal(
    await page
      .getByRole("button", { name: "Run projection", exact: true })
      .isDisabled(),
    true,
  );
  await page
    .getByLabel("Run with these rows and methods", { exact: true })
    .check();
  await page
    .getByRole("button", { name: "Run projection", exact: true })
    .click();
  await page.waitForFunction(
    () =>
      document.querySelector("[role=status]")?.textContent ===
      "Fitting projection…",
  );
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  assert.match(
    await page.getByRole("status").innerText(),
    /Cancelled|Settings changed/,
  );
  await page.getByLabel("Projection", { exact: true }).selectOption("pca");
  await page.getByLabel("Seeded random subsample", { exact: true }).check();
  await page.getByLabel("Sample rows", { exact: true }).fill("300");
  await run();
  assert.match(
    await page.locator(".result-summary").innerText(),
    /300 plotted rows/,
  );
  // Invalid upload is recoverable and does not replace the current table.
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({
      name: "invalid.csv",
      mimeType: "text/csv",
      buffer: Buffer.from("x,x\n1,2"),
    });
  await page.getByRole("alert").waitFor();
  assert.match(await page.getByRole("alert").innerText(), /unique/);
  assert.match(await page.locator(".result-summary").innerText(), /300 plotted rows/);
  await overflow();
  // The page offers exactly the settings that the unit tests exercise.
  const dataset = page.locator('select[aria-label="Dataset"]');
  await dataset.selectOption("blobs-10d");
  const offered = (picker) =>
    page
      .locator(".control-card")
      .filter({ has: page.getByLabel(picker, { exact: true }) })
      .locator("label")
      .evaluateAll((labels) =>
        labels.map((label) =>
          [...label.childNodes]
            .filter((node) => node.nodeType === Node.TEXT_NODE)
            .map((node) => node.textContent)
            .join("")
            .replace(/\s+/g, " ")
            .trim(),
        ),
      );
  for (const [group, picker, title] of [
    ["projection", "Projection", "Method"],
    ["clustering", "Color by", "Color by"],
  ])
    for (const [method, settings] of Object.entries(controls[group])) {
      await page.getByLabel(picker, { exact: true }).selectOption(method);
      if (method === "kernel_pca") {
        await openSettings(picker);
        await page.getByLabel("Projection kernel").selectOption("poly");
      }
      assert.deepEqual(
        (await offered(picker)).filter((text) => text !== title).sort(),
        Object.keys(settings).sort(),
        `settings offered for ${method}`,
      );
    }
  // Refusals reach the user as messages.
  await page
    .getByLabel("Color by", { exact: true })
    .selectOption("none");
  async function refused(message) {
    // A fast fit starts by itself; a setting that cannot run is named, not run.
    if (await runButton().isVisible()) await runButton().click();
    await page.getByRole("alert").waitFor();
    assert.match(await page.getByRole("alert").innerText(), message);
  }
  const projection = page.getByLabel("Projection", { exact: true });
  await projection.selectOption("spectral");
  await refused(/Raise Neighbors/);
  await projection.selectOption("umap");
  await openSettings("Projection");
  await page.getByLabel("Projection minimum spacing").fill("1.5");
  await page.waitForFunction(() =>
    /between 0 and 1/.test(document.querySelector("[role=status]")?.textContent ?? ""),
  );
  assert.equal(await page.getByRole("alert").count(), 0);
  // The line about what to look for goes as soon as a setting makes it untrue.
  await dataset.selectOption("moons");
  await finish();
  assert.match(await page.getByTestId("expect").innerText(), /Two interleaved arcs/);
  await openSettings("Color by");
  await page.getByLabel("Minimum cluster size", { exact: true }).fill("220");
  await finish();
  assert.equal(await page.getByTestId("expect").count(), 0);
  assert.match(await page.getByTestId("grouping-note").innerText(), /found no groups/);
  // Settings of a method that is not in use do not count: UMAP's iterations changed,
  // then back to PCA, is the preset's view again.
  await page.getByLabel("Minimum cluster size", { exact: true }).fill("5");
  await page.getByLabel("Projection", { exact: true }).selectOption("umap");
  await openSettings("Projection");
  await page.getByLabel("Projection iterations", { exact: true }).fill("20");
  await finish();
  assert.equal(await page.getByTestId("expect").count(), 0);
  await page.getByLabel("Projection", { exact: true }).selectOption("pca");
  await finish();
  assert.match(await page.getByTestId("expect").innerText(), /Two interleaved arcs/);
  // The roll opens with PaCMAP on its 1,000 points; t-SNE there takes seconds, so it asks.
  await dataset.selectOption("swiss-roll");
  await finish();
  assert.match(await page.locator(".titlebar h2").innerText(), /^PaCMAP of 3D Swiss Roll/);
  assert.match(await page.locator(".titlebar small").innerText(), /^1,000 points/);
  // Recoloring starts no worker, not even a timing probe.
  const roll0 = await workers();
  await page.getByLabel("Color by", { exact: true }).selectOption("none");
  await page.waitForTimeout(1500);
  assert.equal(await workers(), roll0);
  await page.getByLabel("Color by", { exact: true }).selectOption("truth");
  // The same while a long fit is running: a recoloring starts no timing probe for it either.
  await page.getByLabel("Color by", { exact: true }).selectOption("hdbscan");
  await finish();
  await openSettings("Projection");
  await page.getByLabel("Projection iterations", { exact: true }).fill("200000");
  await cancelButton().waitFor();
  await page.waitForTimeout(800); // the run's own timing and the idle probe have started by now
  const rollRunning = await workers();
  await page.getByLabel("Color by", { exact: true }).selectOption("none");
  await page.waitForTimeout(1500);
  assert.equal(await workers(), rollRunning);
  await cancelButton().click();
  await page.getByLabel("Projection iterations", { exact: true }).fill("450");
  await finish();
  await page.getByLabel("Color by", { exact: true }).selectOption("truth");
  await projection.selectOption("tsne");
  // t-SNE on 1,000 rows takes seconds to a minute whatever the machine: it asks, and
  // does not start by itself on a probe's say-so (an estimate once came out far too low on CI, and it did).
  await expectToAsk("t-SNE on the 1,000-point roll");
  assert.doesNotMatch(await page.locator(".titlebar h2").innerText(), /^t-SNE/);
  // A job that starts while the timing probe runs cuts it short. Here the job is reading a
  // file that turns out to be empty and fails, leaving the same settings with no estimate:
  // the probe must start again, and the page must come to ask, with a time.
  const beforeProbe = await workers();
  await projection.selectOption("kernel_pca");
  // The probe is in flight once its worker exists (the page waits 300 ms for the settings to settle).
  await page.waitForFunction((n) => window.__workers > n, beforeProbe, { timeout: 30000 });
  await page.waitForFunction(() => /Timing a sample/.test(document.querySelector(".run-area")?.innerText ?? ""), {}, { timeout: 30000 });
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("not a table") });
  await page.getByRole("alert").waitFor({ timeout: 30000 });
  await expectToAsk("kernel PCA after a failed file read during its probe");
  assert.match(
    await page.getByRole("button", { name: /^Run projection/ }).innerText(),
    /\(about \d+ (s|min)\)/,
    "the probe was restarted and gave an estimate",
  );
  // A probe that says nothing does not leave the page waiting for good: after the deadline
  // (PROBE_DEADLINE_MS, 15 s) the page asks, without a time, and an answer that comes later
  // fills the time in. The page's clock is paused and moved by the test alone (the 300 ms
  // debounce, the deadline and a delayed file read), and the probe's reply is held back by the
  // test, so nothing depends on how fast the runner or the probe is. Real time is restored after.
  const DEADLINE = 15000;
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 60000));
  await page.evaluate(() => (window.__withhold = true));
  const beforeSilent = await workers();
  await projection.selectOption("isomap");
  await page.clock.runFor(300); // the settings settle: the probe starts
  await page.waitForFunction((n) => window.__workers > n, beforeSilent, { timeout: 30000 });
  await page.clock.runFor(DEADLINE - 3000);
  assert.match(await page.locator(".run-area").innerText(), /Timing a sample/, "the page is still waiting before the deadline");
  await page.clock.runFor(4000);
  await expectToAsk("Isomap with the probe's reply withheld");
  const unanswered = await page.getByRole("button", { name: /^Run projection/ }).innerText();
  assert.doesNotMatch(unanswered, /\(/, `no time is shown without an estimate: ${unanswered}`);
  await page.evaluate(() => {
    window.__withhold = false;
    window.__held.splice(0).forEach((deliver) => deliver());
  });
  await page.getByRole("button", { name: /^Run projection \((about|over) / }).waitFor({ timeout: 60000 });
  // The deadline belongs to its probe. A file read that outlasts the deadline and then fails
  // cuts the probe short: no "none" may be recorded for it by a deadline that should have gone
  // with the probe, and the probe must start again and bring its time.
  await page.evaluate(() => (window.__withhold = true));
  const beforeRead = await workers();
  await projection.selectOption("spectral");
  await page.clock.runFor(300);
  await page.waitForFunction((n) => window.__workers > n, beforeRead, { timeout: 30000 });
  await page.evaluate(() => (window.__delayParse = 40000));
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("not a table") });
  await page.evaluate(() => (window.__withhold = false));
  await page.clock.runFor(DEADLINE + 2000);
  await page.clock.runFor(30000); // the delayed read reaches the worker, and fails
  await page.getByRole("alert").waitFor({ timeout: 30000 });
  await page.evaluate(() => (window.__delayParse = 0));
  await page.clock.runFor(300); // the settings are unchanged: the probe starts again
  await page.getByRole("button", { name: /^Run projection \((about|over) / }).waitFor({ timeout: 60000 });
  await page.clock.resume();
  // t-SNE at its default settings, kept for inspection.
  await dataset.selectOption("moons");
  await projection.selectOption("tsne");
  await run();
  await page.screenshot({ path: `${output}/desktop-tsne.png`, fullPage: true });
  // A long fit shows an estimate before it starts, elapsed and estimated time
  // while it runs, and can be cancelled. 2,000 rows of t-SNE take about a
  // minute; the run is cancelled after a few seconds.
  // A fully numeric file of one row is told what is true of it, not that its columns are empty.
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({ name: "one.csv", mimeType: "text/csv", buffer: Buffer.from("x,y\n1,2") });
  await page.getByText("Only one row has a number in every selected column").waitFor();
  assert.doesNotMatch(await page.getByLabel("About this table", { exact: true }).innerText(), /No row has a number/);
  const slow =
    "x,y,z\n" +
    Array.from(
      { length: 2000 },
      (_, i) => `${Math.sin(i)},${Math.cos(i * 1.3)},${(i % 7) / 7}`,
    ).join("\n");
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({
      name: "slow.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(slow),
    });
  // A new table opens with the generic pair and its fast fit runs by itself;
  // then choose t-SNE for it.
  await finish();
  assert.match(await page.locator(".result-summary").innerText(), /2,000 plotted rows/);
  await projection.selectOption("tsne");
  // A slow fit keeps the previous result, says so, and shows the Run button with
  // its estimate where it can be seen, even with the settings open and a short window.
  const start = await expectToAsk("t-SNE on 2,000 rows");
  assert.match(await start.innerText(), /\((about|over) /);
  assert.equal(await page.locator(".estimate[data-ms]").count(), 0);
  assert.match(await page.locator(".titlebar .previous").innerText(), /previous result/);
  await openSettings("Projection");
  for (const [width, height] of [[1440, 900], [1280, 700]]) {
    await page.setViewportSize({ width, height });
    assert.equal(
      await start.evaluate((el) => {
        const r = el.getBoundingClientRect();
        return r.top >= 0 && r.bottom <= innerHeight;
      }),
      true,
      `the Run button is inside a ${width}x${height} window`,
    );
  }
  await page.setViewportSize({ width: 1440, height: 1100 });
  // While the fit starts, reports and runs, nothing moves: the plot, the cards of the
  // column, the run area and its parts, and the Run button's place, which Cancel takes.
  const layout = () =>
    page.evaluate(() => {
      const box = (el) => {
        if (!el) return null;
        const r = el.getBoundingClientRect();
        return [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)];
      };
      const q = (s) => document.querySelector(s);
      const button = q(".run-bar button");
      const [x, y, , height] = box(button) ?? [null, null, null, null];
      return {
        plots: box(q(".stage .plots")),
        canvas: box(q(".stage canvas")),
        titlebar: box(q(".titlebar")),
        body: box(q(".controls-body")),
        cards: [...document.querySelectorAll(".controls-body .control-card, .controls-body .group")].map(box),
        runArea: box(q(".run-area")),
        status: box(q(".status-line")),
        slot: box(q(".progress-slot")),
        button: [x, y, height],
      };
    });
  const idle = await layout();
  await start.click();
  const seen = new Set();
  for (let i = 0; i < 24; i++) {
    await page.waitForTimeout(250);
    seen.add(await page.locator(".run-area").innerText());
    assert.deepEqual(await layout(), idle, `the layout moved ${i * 250} ms into the fit`);
  }
  assert.ok(seen.size > 1, "the progress lines did change while the layout held");
  // The previous result recedes, the marks only: hovering a point of it shows a tooltip, and the
  // titles, footers and tooltip are at full strength (no ancestor dims them), the canvas at 0.6.
  const box = await page.locator(".plot canvas").first().boundingBox();
  let tip = false;
  for (let y = 0.1; y < 0.95 && !tip; y += 0.04)
    for (let x = 0.1; x < 0.95 && !tip; x += 0.04) {
      await page.mouse.move(box.x + box.width * x, box.y + box.height * y);
      tip = (await page.locator(".plot .tooltip").count()) > 0;
    }
  assert.ok(tip, "a point of the previous result can be hovered");
  const effective = (selector) =>
    page.evaluate((selector) => {
      let product = 1;
      for (let el = document.querySelector(selector); el; el = el.parentElement) product *= Number(getComputedStyle(el).opacity);
      return product;
    }, selector);
  assert.equal(await effective(".plot .tooltip"), 1, "the tooltip is not dimmed");
  assert.equal(await effective(".plot footer"), 1, "the footer is not dimmed");
  assert.equal(await effective(".plot header"), 1, "the title line is not dimmed");
  assert.equal(await effective(".plot canvas"), 0.6, "the previous result's marks are dimmed once");
  await page.mouse.move(2, 2);
  // At doubled default text size the rows grow with their text: nothing is clipped
  // vertically, and the layout still holds from one frame to the next.
  await page.evaluate(() => (document.documentElement.style.fontSize = "32px"));
  const clipped = () =>
    page.evaluate(() =>
      [...document.querySelectorAll(".status-line, .progress-slot .line, .run-bar button")]
        .filter((el) => el.scrollHeight > el.clientHeight + 1)
        .map((el) => `${el.className || el.tagName}: ${el.scrollHeight} > ${el.clientHeight}`),
    );
  assert.deepEqual(await clipped(), [], "nothing is clipped at doubled text size");
  const doubled = await layout();
  for (let i = 0; i < 8; i++) {
    await page.waitForTimeout(250);
    assert.deepEqual(await clipped(), [], `clipped at doubled text size, ${i * 250} ms later`);
    assert.deepEqual(await layout(), doubled, `the layout moved at doubled text size, ${i * 250} ms later`);
  }
  await page.evaluate(() => (document.documentElement.style.fontSize = ""));
  await page.waitForFunction(
    () =>
      /\d+ s elapsed · estimated total about .* left/.test(
        document.querySelector(".timing")?.textContent ?? "",
      ),
    {},
    { timeout: 30000 },
  );
  assert.equal(
    await page.locator('.timing progress[aria-label^="Estimated progress"]').count(),
    1,
  );
  // Stage 2D: the fit's own bar and line, from the worker's progress events.
  await page
    .locator(".timing .fit-progress")
    .waitFor({ state: "visible", timeout: 30000 });
  assert.match(
    await page.locator(".timing .fit-progress").innerText(),
    /^(Neighbors|Affinities|Initialization|Optimization|Eigensolver|Shortest paths|Tree|Expansion)\b/,
  );
  assert.equal(
    await page.locator('.timing progress[aria-label^="Progress of the current step"]').count(),
    1,
  );
  await page.screenshot({
    path: `${output}/desktop-long-fit.png`,
    fullPage: true,
  });
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  assert.match(await page.getByRole("status").innerText(), /Cancelled|Settings changed/);
  assert.equal(await page.locator(".timing").count(), 0);
  // The page stays usable after cancelling.
  // PCA's result for these rows is still on the page, so nothing needs to run.
  await projection.selectOption("pca");
  assert.match(
    await page.locator(".result-summary").innerText(),
    /2,000 plotted rows/,
  );
  assert.equal(await page.locator(".plots.stale").count(), 0);
  // The estimate is for the fit that runs: kernel PCA on 600 rows, estimated, then fitted, with
  // progress reported as in every run. It was a quarter of the real time when the probes were plain fits.
  const rollCsv = (n) => {
    let a = 7;
    const rnd = () => ((a = (a * 48271) % 2147483647) / 2147483647);
    const rows = ["x,y,z"];
    for (let i = 0; i < n; i++) {
      const u = 1.5 * Math.PI * (1 + 2 * (i / n));
      rows.push(`${u * Math.cos(u) + rnd() * 0.3},${rnd() * 10},${u * Math.sin(u) + rnd() * 0.3}`);
    }
    return rows.join("\n");
  };
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({ name: "roll600.csv", mimeType: "text/csv", buffer: Buffer.from(rollCsv(600)) });
  await finish();
  await page.getByLabel("Projection", { exact: true }).selectOption("kernel_pca");
  const kpca = await expectToAsk("kernel PCA on 600 rows");
  // Estimates of 90 s or more are shown in minutes.
  const shown = (await kpca.innerText()).match(/about (\d+) (s|min)/);
  const promised = Number(shown[1]) * (shown[2] === "min" ? 60 : 1);
  await kpca.click();
  await finish();
  const took = Number((await page.locator(".titlebar small").innerText()).match(/fitted in ([\d.]+) s/)[1]);
  // Not asserted: how close the estimate is to the fit depends on the machine's load during the
  // probe and during the fit, and the load of a shared runner changes between the two (the
  // estimate once read 75 s for a fit of 13 s while other jobs ran). The estimate's calibration
  // is checked where it can be controlled (tests/estimate.test.ts); here it is only reported.
  console.log(`kernel PCA on 600 rows: estimated ${promised} s, took ${took} s (not asserted)`);
  assert.ok(promised > 0 && took > 0);
  // While k-means colors 10,001 rows its time is not estimated, and the running line says what
  // the estimate covers.
  const many = "x,y,z\n" + Array.from({ length: 10001 }, (_, i) => `${Math.sin(i)},${Math.cos(i * 1.3)},${(i % 7) / 7}`).join("\n");
  await page
    .getByLabel("Upload CSV or Parquet", { exact: true })
    .setInputFiles({ name: "many.csv", mimeType: "text/csv", buffer: Buffer.from(many) });
  await finish();
  await page.getByLabel("Color by", { exact: true }).selectOption("kmeans");
  await page.getByLabel("Projection", { exact: true }).selectOption("tsne");
  await page.getByLabel("Run with these rows and methods", { exact: true }).check();
  const big = await expectToAsk("t-SNE on 10,001 rows with k-means");
  await big.click();
  await page.waitForFunction(() => /without k-means/.test(document.querySelector(".run-area")?.textContent ?? ""), {}, { timeout: 120000 });
  assert.doesNotMatch(await page.locator(".progress-slot .line").first().innerText(), /estimated total|left/);
  await cancelButton().click();
  assert.deepEqual(errors, []);
  assert.deepEqual(external, []);
  console.log(
    JSON.stringify({
      status: "passed",
      csv: true,
      parquet: true,
      dragDrop: true,
      largeRows: 20000,
      cancel: true,
      linkedHover: true,
      mobileWidth: 390,
      pageErrors: errors,
      externalRequests: external,
      screenshots: output,
    }),
  );
  // No flash of the wrong theme: with a stored choice that differs from the system's, the
  // page is themed before its first paint and its theme never changes afterwards.
  const flash = await browser.newPage({ viewport: { width: 800, height: 600 }, colorScheme: "dark" });
  await flash.addInitScript(() => {
    localStorage.setItem("raso-theme", "light");
    window.__themes = [];
    new MutationObserver(() => window.__themes.push([document.documentElement.dataset.theme, performance.now()])).observe(document, { subtree: true, attributes: true, attributeFilter: ["data-theme"] });
    window.__paint = null;
    new PerformanceObserver((list) => { for (const e of list.getEntries()) if (e.name === "first-paint") window.__paint = e.startTime; }).observe({ type: "paint", buffered: true });
  });
  await flash.goto(base);
  await flash.waitForFunction(() => window.__paint !== null);
  const log = await flash.evaluate(() => ({ themes: window.__themes, paint: window.__paint }));
  assert.deepEqual(log.themes.map(([v]) => v), ["light"], "the theme is set once");
  assert.ok(log.themes[0][1] < log.paint, "before the first paint");
  await flash.close();
  // Storage that is blocked (reading it throws) or holds nonsense falls through to the
  // system's preference, before the first paint, whichever the preference is.
  for (const scheme of ["light", "dark"])
    for (const storage of ["blocked", "garbage"]) {
      const probe = await browser.newPage({ viewport: { width: 800, height: 600 }, colorScheme: scheme });
      await probe.addInitScript((storage) => {
        if (storage === "blocked")
          Object.defineProperty(window, "localStorage", { get() { throw new DOMException("blocked", "SecurityError"); } });
        else localStorage.setItem("raso-theme", "banana");
        window.__themes = [];
        new MutationObserver(() => window.__themes.push([document.documentElement.dataset.theme, performance.now()])).observe(document, { subtree: true, attributes: true, attributeFilter: ["data-theme"] });
        window.__paint = null;
        new PerformanceObserver((list) => { for (const e of list.getEntries()) if (e.name === "first-paint") window.__paint = e.startTime; }).observe({ type: "paint", buffered: true });
      }, storage);
      await probe.goto(base);
      await probe.waitForFunction(() => window.__paint !== null);
      await probe.waitForSelector(".theme-toggle");
      const seen = await probe.evaluate(() => ({ themes: window.__themes, paint: window.__paint }));
      assert.deepEqual(seen.themes.map(([v]) => v), [scheme], `${storage} storage under a ${scheme} system: the theme is set once, to the system's`);
      assert.ok(seen.themes[0][1] < seen.paint, `${storage} storage under a ${scheme} system: before the first paint`);
      await probe.close();
    }
  console.log("theme checks passed");
} catch (e) {
  console.error("page at failure:", JSON.stringify(await diagnose().catch(() => null)));
  await page.screenshot({ path: `${output}/failure.png`, fullPage: true }).catch(() => {});
  throw e;
} finally {
  await browser.close();
  server?.kill();
}
