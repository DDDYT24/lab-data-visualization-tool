// @vitest-environment jsdom
import { afterEach, expect, it } from "vitest";

import { forgetHandoff, forgetUnsaved, handedOver, handOver, setAsideHandoff, takeBackHandoff } from "./handoff";

afterEach(forgetUnsaved);

it("gives an unsaved table back with its restored project, and only then", () => {
  const given = { files: [new File(["1"], "a.csv")] };
  handOver("p1", given);
  setAsideHandoff("p1");
  expect(handedOver("p1")).toBeUndefined();
  takeBackHandoff("p1");
  expect(handedOver("p1")).toBe(given);
  setAsideHandoff("p1");
  forgetHandoff("p1");
  takeBackHandoff("p1");
  expect(handedOver("p1")).toBeUndefined();
});
