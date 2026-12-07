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
const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });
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
async function finish() {
  await page
    .getByRole("button", { name: /^Run (comparison|projection)$/ })
    .waitFor();
  await page.waitForFunction(
    () => document.querySelector("[role=status]")?.textContent === "Finished",
    {},
    { timeout: 60000 },
  );
  assert.equal(await page.getByRole("alert").count(), 0);
}
async function run() {
  await page
    .getByRole("button", { name: /^Run (comparison|projection)$/ })
    .click();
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
  // An uploaded table has no truth to color by.
  assert.equal(
    await page
      .getByLabel("Color by", { exact: true })
      .locator("option")
      .count(),
    6,
  );
  await page.locator(".data-options summary").click();
  assert.equal(
    await page.getByLabel("Point label / ID", { exact: true }).inputValue(),
    "0",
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
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page
    .getByRole("button", { name: "Compare two methods", exact: true })
    .click();
  await page.getByLabel("Projection B", { exact: true }).selectOption("svd");
  for (const m of ["hdbscan", "kmeans", "dbscan", "agglomerative", "gmm"]) {
    await page.getByLabel("Color by", { exact: true }).selectOption(m);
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
  await page
    .getByRole("button", { name: "Single method", exact: true })
    .click();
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
  await run();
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
      if (method === "kernel_pca")
        await page.getByLabel("Projection kernel").selectOption("poly");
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
    await page
      .getByRole("button", { name: "Run projection", exact: true })
      .click();
    await page.getByRole("alert").waitFor();
    assert.match(await page.getByRole("alert").innerText(), message);
  }
  const projection = page.getByLabel("Projection", { exact: true });
  await projection.selectOption("spectral");
  await refused(/Raise Neighbors/);
  await projection.selectOption("umap");
  await page.getByLabel("Projection minimum spacing").fill("1.5");
  await refused(/between 0 and 1/);
  // The line about what to look for goes as soon as a setting makes it untrue.
  await dataset.selectOption("moons");
  await run();
  assert.match(await page.getByTestId("expect").innerText(), /Two interleaved arcs/);
  await page.getByLabel("Minimum cluster size", { exact: true }).fill("220");
  await run();
  assert.equal(await page.getByTestId("expect").count(), 0);
  // Settings of a method that is not in use do not count: UMAP's iterations changed,
  // then back to PCA, is the preset's view again.
  await page.getByLabel("Minimum cluster size", { exact: true }).fill("5");
  await page.getByLabel("Projection", { exact: true }).selectOption("umap");
  await page.getByLabel("Projection iterations", { exact: true }).fill("20");
  await run();
  assert.equal(await page.getByTestId("expect").count(), 0);
  await page.getByLabel("Projection", { exact: true }).selectOption("pca");
  await run();
  assert.match(await page.getByTestId("expect").innerText(), /Two interleaved arcs/);
  // t-SNE at its default settings, kept for inspection.
  await dataset.selectOption("moons");
  await projection.selectOption("tsne");
  await run();
  await page.screenshot({ path: `${output}/desktop-tsne.png`, fullPage: true });
  // A long fit shows an estimate before it starts, elapsed and estimated time
  // while it runs, and can be cancelled. 2,000 rows of t-SNE take about a
  // minute; the run is cancelled after a few seconds.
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
  // A new table opens with the generic pair; choose t-SNE for it.
  await projection.selectOption("tsne");
  await page
    .locator(".estimate[data-ms]")
    .waitFor({ state: "visible", timeout: 60000 });
  assert.match(
    await page.locator(".estimate").innerText(),
    /Estimated fitting time on this machine: (about|over)/,
  );
  const start = page.getByRole("button", {
    name: "Run projection",
    exact: true,
  });
  await start.click();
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
  assert.match(await page.getByRole("status").innerText(), /Cancelled/);
  assert.equal(await page.locator(".timing").count(), 0);
  // The page stays usable after cancelling.
  await projection.selectOption("pca");
  await run();
  assert.match(
    await page.locator(".result-summary").innerText(),
    /2,000 plotted rows/,
  );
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
} finally {
  await browser.close();
  server?.kill();
}
