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
    // Tests that type into the table take up to 5 s alone and longer beside the others.
    testTimeout: 20_000,
    exclude: [...configDefaults.exclude, "e2e/**"],
  },
});
