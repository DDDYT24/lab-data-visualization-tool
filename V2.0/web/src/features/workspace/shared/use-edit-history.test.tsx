// @vitest-environment jsdom
import { act, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { NextIntlClientProvider } from "next-intl";

import en from "@/messages/en.json";
import { EditHistoryButtons, useEditHistory } from "./use-edit-history";

type State = { colour: string; text: string };
let history: ReturnType<typeof useEditHistory<State, State>>;
let shown: State;

function Surface() {
  const [value, setValue] = useState<State>({ colour: "#000000", text: "" });
  const edits = useEditHistory<State, State>({
    value, restore: setValue, active: true, apply: (_, patch) => patch,
    diff: (from, to) => from.colour === to.colour && from.text === to.text ? null : to,
  });
  useEffect(() => { history = edits; shown = value; });
  const change = (part: Partial<State>, key: string) => { const next = { ...value, ...part }; edits.record(next, { key }); setValue(next); };
  return <>
    <input type="color" value={value.colour} onChange={(event) => change({ colour: event.target.value }, "colour")} />
    <input type="text" value={value.text} onChange={(event) => change({ text: event.target.value }, "text")} />
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC"><EditHistoryButtons history={edits} disabled={false} compact /></NextIntlClientProvider>
  </>;
}

let container: HTMLElement, root: ReturnType<typeof createRoot>;
beforeEach(async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
  await act(async () => root.render(<Surface />));
});
afterEach(async () => { await act(async () => root.unmount()); container.remove(); vi.unstubAllGlobals(); });

const field = (type: string) => container.querySelector<HTMLInputElement>(`input[type=${type}]`)!;
/** What the browser does while a value is dragged or typed: the value, then an `input` event. */
async function enter(input: HTMLInputElement, value: string) {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}
const close = (input: HTMLInputElement) => act(async () => { input.dispatchEvent(new Event("change", { bubbles: true })); });

it("does not name the next step under a pointer that has just taken one", async () => {
  await enter(field("color"), "#010101"); await close(field("color"));
  await enter(field("text"), "a");
  const undo = () => container.querySelector("button")!;
  const before = undo().title;
  expect(before).toBe(undo().getAttribute("aria-label"));
  await act(async () => undo().click());
  expect(undo().title).toBe("");
  expect(undo().getAttribute("aria-label")).not.toBe(before);
  await act(async () => undo().dispatchEvent(new MouseEvent("mouseout", { bubbles: true, relatedTarget: document.body })));
  expect(undo().title).toBe(undo().getAttribute("aria-label"));
});

it("takes one visit to a colour picker as one step", async () => {
  await act(async () => field("text").focus());
  await enter(field("text"), "a");
  await act(async () => field("color").focus());
  for (let red = 1; red <= 60; red += 1) await enter(field("color"), `#${red.toString(16).padStart(2, "0")}0000`);
  await close(field("color"));
  expect(history.stack.undo).toHaveLength(2);
  // Opened again without leaving the field, it is another choice.
  await enter(field("color"), "#00ff00");
  await enter(field("color"), "#00ff01");
  expect(history.stack.undo).toHaveLength(3);
  await act(async () => history.undo());
  expect(shown).toEqual({ colour: "#3c0000", text: "a" });
  await act(async () => history.undo());
  expect(shown).toEqual({ colour: "#000000", text: "a" });
  await act(async () => history.undo());
  expect(shown).toEqual({ colour: "#000000", text: "" });
});
