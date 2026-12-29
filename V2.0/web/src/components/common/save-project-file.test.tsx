// @vitest-environment jsdom
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { LabVizApiError } from "@/lib/api/labviz-api";
import { saveBlob } from "@/lib/save-blob";
import en from "@/messages/en.json";

import { useSaveProjectFile } from "./save-project-file";

const api = vi.hoisted(() => ({ projectFile: vi.fn(), projectFileLeftOut: vi.fn() }));
vi.mock("@/lib/save-blob", () => ({ saveBlob: vi.fn() }));
vi.mock("@/lib/api/labviz-api", async (original) => ({ ...await original<object>(), labvizApi: api }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const none = { quickPlot: false, panels: 0, figures: 0, outputs: 0, templates: 0, workbook: null };
const blob = new Blob(["PK"]);

function Program({ unsaved }: { unsaved: boolean }) {
  const file = useSaveProjectFile();
  return <><button onClick={() => file.save({ id: "p1", title: "Dose", unsaved })}>go</button>{file.dialog}</>;
}
const click = (name: string) => act(async () => [...document.querySelectorAll("button")].find((item) => item.textContent === name)!.click());
let stop = async () => {};
async function start(unsaved = false) {
  const root = createRoot(document.body.appendChild(document.createElement("div")));
  stop = async () => act(async () => root.unmount());
  await act(async () => root.render(<NextIntlClientProvider locale="en" messages={en}><Program unsaved={unsaved} /></NextIntlClientProvider>));
  await click("go");
}

beforeEach(() => { api.projectFile.mockResolvedValue(blob); api.projectFileLeftOut.mockResolvedValue(none); });
afterEach(async () => { await stop(); document.body.replaceChildren(); vi.clearAllMocks(); });

it("saves at once when all of the project is in the file", async () => {
  await start();
  expect(saveBlob).toHaveBeenCalledWith(blob, "Dose.labviz");
  expect(document.querySelector('[role="dialog"]')).toBeNull();
});

it("names what stays out first, and saves nothing when that is not wanted", async () => {
  api.projectFileLeftOut.mockResolvedValue({ quickPlot: true, panels: 2, figures: 1, outputs: 3, templates: 1, workbook: "Dose.xlsx" });
  await start(true);
  expect([...document.querySelectorAll('[role="dialog"] li')].map((item) => item.textContent)).toEqual([
    "Changes that are not saved yet",
    "The quick plot of the imported file",
    "2 captured quick plots, and the figure with them",
    "The link to Dose.xlsx",
    "The earlier results of 1 template",
    "3 output packages",
  ]);
  await click("Cancel");
  expect(api.projectFile).not.toHaveBeenCalled();
  await click("go");
  await click("Save");
  expect(saveBlob).toHaveBeenCalledWith(blob, "Dose.labviz");
});

it("says why nothing was saved", async () => {
  api.projectFile.mockRejectedValue(new LabVizApiError("", 422, "project-file-size"));
  await start();
  expect(document.body.textContent).toContain("The project is too large for one file.");
  expect(saveBlob).not.toHaveBeenCalled();
});
