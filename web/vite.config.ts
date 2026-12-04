import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

export default defineConfig({
  base: process.env.VITE_BASE ?? "/raso/",
  plugins: [svelte()],
  // The package finds its .wasm with new URL(..., import.meta.url), which
  // dependency pre-bundling would break; the demo also passes the URL to init().
  optimizeDeps: { exclude: ["@mmacpherson/raso"] },
  build: {
    target: "es2022",
  },
});
