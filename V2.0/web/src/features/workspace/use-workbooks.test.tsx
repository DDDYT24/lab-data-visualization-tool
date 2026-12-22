// @vitest-environment jsdom
import { act, useEffect } from "react";
import { NextIntlClientProvider } from "next-intl";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { researchApi } from "@/lib/api/research-api";
import messages from "@/messages/en.json";
import { useWorkbooks } from "./use-workbooks";

let root: Root;
let asTables: ReturnType<typeof useWorkbooks>["asTables"];
function Harness() {
  const workbooks = useWorkbooks("p");
  useEffect(() => { asTables = workbooks.asTables; });
  return workbooks.picker;
}
async function click(name: string) {
  const button = [...document.querySelectorAll<HTMLElement>('[role="dialog"] button, [role="dialog"] [role="button"]')].find((item) => item.textContent === name);
  await act(async () => button!.click());
}

beforeEach(async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  root = createRoot(document.body.appendChild(document.createElement("div")));
  await act(async () => root.render(<NextIntlClientProvider locale="en" messages={messages} timeZone="UTC"><Harness /></NextIntlClientProvider>));
});
afterEach(async () => {
  await act(async () => root.unmount());
  document.body.replaceChildren(); vi.unstubAllGlobals(); vi.restoreAllMocks();
});

const csv = new File(["x\n1\n"], "a.csv");
const book = new File(["zip"], "runs.xlsx");

it("reads the only sheet without asking and leaves other files alone", async () => {
  vi.spyOn(researchApi, "workbook").mockResolvedValue({ file: "runs.xlsx", sheets: ["Data"], sheet: "Data", text: "x\r\n1\r\n" });
  const tables = await asTables([csv, book]);
  expect(tables!.map((file) => file.name)).toEqual(["a.csv", "runs.xlsx [Data].tsv"]);
  expect(tables![0]).toBe(csv);
  expect(tables![1].size).toBe(6);
  expect(document.querySelector('[role="dialog"]')).toBeNull();
});

it("asks which of several sheets to read, and reads none when cancelled", async () => {
  const read = vi.spyOn(researchApi, "workbook").mockImplementation(async (_id, _file, sheet) => (
    { file: "runs.xlsx", sheets: ["One", "Two"], sheet: sheet ?? null, text: sheet ? "x\r\n" : "" }));
  let answer = asTables([book]);
  await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).not.toBeNull());
  await click("Two");
  expect((await answer)!.map((file) => file.name)).toEqual(["runs.xlsx [Two].tsv"]);
  expect(read).toHaveBeenLastCalledWith("p", book, "Two");
  answer = asTables([book]);
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
  await click("Cancel");
  expect(await answer).toBeNull();
});
