import path from "node:path";
import { configDefaults, defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
    },
  },
  test: {
    environment: "node",
    // See vitest.setup.ts. Tests that type into the table take the longest.
    setupFiles: ["./vitest.setup.ts"],
    testTimeout: 120_000,
    exclude: [...configDefaults.exclude, "e2e/**"],
  },
});
