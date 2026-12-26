import { vi } from "vitest";

// A test goes on as soon as what it waits for is there. A limit only finds one that hangs, so it
// leaves room for a slow computer, and it stands here and in vitest.config.ts, not in the tests.
const { waitFor } = vi;
vi.waitFor = (callback, options = { timeout: 30_000 }) => waitFor(callback, options);
