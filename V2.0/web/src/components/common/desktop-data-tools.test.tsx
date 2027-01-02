// @vitest-environment jsdom
import React, {act} from "react";
import {createRoot, type Root} from "react-dom/client";
import {NextIntlClientProvider} from "next-intl";
import {afterEach, expect, it, vi} from "vitest";
import {DesktopDataTools} from "./desktop-data-tools";

(globalThis as typeof globalThis & {IS_REACT_ACT_ENVIRONMENT: boolean}).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root | undefined, container: HTMLDivElement;
const first = "a".repeat(32), second = "b".repeat(32);
let next: string | null;
const asked: {route: string; body: unknown; signal: unknown}[] = [];
async function mount({waiting=false, fail=false, locale="en", status={}, refuse=null as null | string}={}) {
  asked.length = 0;
  next = second;
  Object.defineProperty(window, "labvizDesktopTransport", {configurable:true, value:{url:"http://127.0.0.1:51234/preferences",token:"test-only"}});
  vi.stubGlobal("fetch", vi.fn(async (url: URL, options: RequestInit) => {
    if (String(url).endsWith("/maintenance/select-copy")) {
      if (fail) return {ok:false,json:async()=>({message:"The restored copy has not completed verification"})};
      next = JSON.parse(String(options.body)).copyId;
      return {ok:true,json:async()=>({selected:true,nextCopyId:next})};
    }
    if (options.method === "POST") {
      asked.push({route: new URL(url).pathname, body: JSON.parse(String(options.body)), signal: options.signal});
      if (refuse) return {ok:false,json:async()=>({code:refuse,message:"Refused by the runtime"})};
      return {ok:true,json:async()=>({state:"waiting",action:"backup"})};
    }
    return {ok:true,json:async()=>({operation:{state:waiting?"waiting":"completed",action:"verify"},backups:[],profiles:{activeCopyId:null,nextCopyId:next,copies:[{copyId:first,profileId:"p1"},{copyId:second,profileId:"p2"}],unavailableCopies:1},...status})};
  }));
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async()=>root!.render(<NextIntlClientProvider locale={locale} messages={{}} timeZone="UTC"><DesktopDataTools/></NextIntlClientProvider>));
}
function button(text:string) {return Array.from(container.querySelectorAll("button")).find(b=>b.textContent===text)!;}
afterEach(async()=>{if(root) await act(async()=>root!.unmount());root=undefined;container?.remove();vi.unstubAllGlobals();});
it("shows current and next profiles and keeps older copies selectable after verification", async()=>{
  await mount();
  expect(container.querySelector('[data-testid="desktop-active-profile"]')?.textContent).toContain("Original profile");
  expect(container.querySelector('[data-testid="desktop-next-profile"]')?.textContent).toContain("bbbbbbbb");
  expect(container.textContent).toContain("Their files are retained");
  const select=Array.from(container.querySelectorAll('[role="combobox"]')).at(-1)!;
  await act(async()=>select.dispatchEvent(new MouseEvent("mousedown",{bubbles:true})));
  const option=Array.from(document.querySelectorAll('[role="option"]')).find(o=>o.textContent?.includes("aaaaaaaa"))!;
  await act(async()=>option.dispatchEvent(new MouseEvent("click",{bubbles:true})));
  await act(async()=>button("Use selected copy on next launch").click());
  expect(next).toBe(first);
  expect(container.querySelector('[data-testid="desktop-next-profile"]')?.textContent).toContain("aaaaaaaa");
  expect(container.querySelector('[data-testid="desktop-active-profile"]')?.textContent).toContain("Original profile");
  await act(async()=>button("Use original profile on next launch").click());expect(next).toBeNull();
  expect(container.textContent).toContain("Exit LabViz and reopen it");
});
it("saves a backup in a folder the user picks and restores one from there",async()=>{
  await mount();expect(button("Back up to a folder…")).toBeUndefined();expect(button("Restore from a folder…")).toBeUndefined();
  await act(async()=>root!.unmount());container.remove();
  await mount({status:{canChoose:true,operation:null}});
  await act(async()=>button("Back up to a folder…").click());
  // The dialog of the window may stay open for longer than any other answer takes.
  expect(asked).toEqual([{route:"/maintenance/submit-outside",body:{action:"backup"},signal:undefined}]);
  await act(async()=>root!.unmount());container.remove();
  await mount({status:{canChoose:true,operation:null}});
  await act(async()=>button("Restore from a folder…").click());
  expect(asked[0]).toMatchObject({route:"/maintenance/submit-outside",body:{action:"restore"}});
});
it.each([["backup-not-found","这个文件夹里没有 LabViz 备份"],["backups-in-folder","有多份备份"],["folder-unusable","这个文件夹不能用"],["backup-damaged","已损坏或不完整"],["backup-newer","请先更新 LabViz"]])("says %s in the interface language",async(code,words)=>{
  await mount({locale:"zh",refuse:code,status:{canChoose:true,operation:null}});
  await act(async()=>button("从文件夹恢复…").click());
  expect(container.textContent).toContain(words);expect(container.textContent).not.toContain("Refused by the runtime");
});
it("says after restoring what opens next, and no longer once the original profile is chosen",async()=>{
  await mount({status:{operation:{state:"completed",action:"restore",copyId:second}}});
  expect(container.textContent).toContain("The backup is restored as a copy. Exit LabViz and open it again to work with it.");
  await act(async()=>root!.unmount());container.remove();
  await mount({status:{operation:{state:"completed",action:"restore",copyId:first}}});
  expect(container.textContent).toContain("The backup is restored as a copy.");expect(container.textContent).not.toContain("to work with it");
});
it("keeps the backup of the last operation chosen and says where it is",async()=>{
  const backups=[{backupId:first,createdUtcSeconds:1},{backupId:second,createdUtcSeconds:2}];
  await mount({status:{backups,operation:{state:"completed",action:"backup",backupId:second,backupDirectory:"D:/USB/LabViz-backup"}}});
  expect(container.textContent).toContain("Backed up to D:/USB/LabViz-backup");
  await act(async()=>button("Verify backup").click());
  expect(asked[0]?.body).toEqual({action:"verify",backupId:second});
});
it("disables profile switching while maintenance is waiting",async()=>{
  await mount({waiting:true}); expect(button("Use original profile on next launch").disabled).toBe(true);
  expect(button("Use selected copy on next launch").disabled).toBe(true);
});
it("reports a rejected selection without claiming success or changing the next profile",async()=>{
  await mount({fail:true});await act(async()=>button("Use original profile on next launch").click());
  expect(container.textContent).toContain("has not completed verification");
  expect(container.textContent).not.toContain("Exit LabViz and reopen it");expect(next).toBe(second);
});
it("says in the interface language that the desktop host did not answer",async()=>{
  Object.defineProperty(window, "labvizDesktopTransport", {configurable:true, value:{url:"http://127.0.0.1:51234/preferences",token:"test-only"}});
  vi.stubGlobal("fetch", vi.fn(async()=>{throw new TypeError("Failed to fetch");}));
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async()=>root!.render(<NextIntlClientProvider locale="zh" messages={{}} timeZone="UTC"><DesktopDataTools/></NextIntlClientProvider>));
  expect(container.textContent).toContain("LabViz 没有响应数据工具，请重试。");
  expect(container.textContent).not.toContain("Failed to fetch");
});
it.each([["en","the links to your workbooks with their file locations"],["zh","工作簿链接及其文件位置"]] as const)("says what of a linked workbook a backup holds, in %s",async(locale,words)=>{
  await mount();
  await act(async()=>root!.render(<NextIntlClientProvider locale={locale} messages={{}} timeZone="UTC"><DesktopDataTools/></NextIntlClientProvider>));
  expect(container.textContent).toContain(words);
});
