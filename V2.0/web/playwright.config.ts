import { defineConfig, devices } from "@playwright/test";

const port = Number(process.env.PLAYWRIGHT_PORT ?? 3_100);
const baseURL = process.env.PLAYWRIGHT_BASE_URL ?? `http://localhost:${port}`;
const nodeOptions = [process.env.NODE_OPTIONS, "--unhandled-rejections=strict"]
  .filter(Boolean)
  .join(" ");

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 2 : 0,
  reporter: process.env.CI ? [["github"], ["line"]] : "list",
  timeout: 90_000,
  // Keep cold Turbopack compilation from competing with too many browser workers.
  workers: 2,
  expect: {
    // A live spec waits for the real drawing and saving, which other work on the computer slows; the speed itself has specs of its own.
    timeout: process.env.LABVIZ_E2E_LIVE ? 30_000 : 10_000,
    toHaveScreenshot: {
      caret: "initial",
      // A page is mostly empty: at 3 % a whole new look still passed.
      maxDiffPixelRatio: 0.002,
    },
  },
  snapshotPathTemplate: "{testDir}/{testFilePath}-snapshots/{arg}-{platform}{ext}",
  use: {
    baseURL,
    colorScheme: "light",
    locale: "en-US",
    screenshot: "only-on-failure",
    timezoneId: "UTC",
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "chromium",
      testIgnore: /mobile\.spec\.ts/,
      use: { ...devices["Desktop Chrome"] },
    },
    {
      name: "mobile-chromium",
      testMatch: /(?:mobile|performance)\.spec\.ts/,
      use: { ...devices["Pixel 5"] },
    },
    {
      name: "firefox-smoke",
      testMatch: /(?:cross-browser|performance|live-samples|one-interface)\.spec\.ts/,
      use: { ...devices["Desktop Firefox"] },
    },
    {
      name: "webkit-smoke",
      testMatch: /(?:cross-browser|performance|live-samples|one-interface)\.spec\.ts/,
      use: { ...devices["Desktop Safari"] },
    },
  ],
  webServer: process.env.PLAYWRIGHT_BASE_URL
    ? undefined
    : {
        // Longer than any pause of a spec: its own requests, unlike a browser's, fail when the server closes the connection they take up again.
        command: `npm run build && npm run start -- --hostname localhost --port ${port} --keepAliveTimeout 300000`,
        env: {
          ...process.env,
          LABVIZ_E2E_BUILD: "1",
          NEXT_TELEMETRY_DISABLED: "1",
          NODE_OPTIONS: nodeOptions,
        },
        reuseExistingServer: false,
        stderr: "pipe",
        stdout: "pipe",
        timeout: 120_000,
        url: baseURL,
      },
});
