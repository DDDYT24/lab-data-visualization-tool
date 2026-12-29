// @vitest-environment jsdom
import React, {act, useState} from 'react';
import {createRoot, type Root} from 'react-dom/client';
import {NextIntlClientProvider} from 'next-intl';
import {QueryClient, QueryClientProvider} from '@tanstack/react-query';
import {afterEach, beforeEach, expect, it, vi} from 'vitest';
import {DesktopSession, useDesktopDraft, forgetDesktopProject, hasUnsavedDrafts, setAsideDesktopProject, takeBackDesktopProject} from '@/components/layout/desktop-session';
import type { ChartHistory } from '@/domain/research-charts';
import type { PreflightReport } from '@/domain/preflight-report';
import en from '@/messages/en.json';
import { WithBar } from "./shared/bar-fixture";
import {ResearchChartWorkspace} from './chart/research-chart-workspace';
import {WithChartEditor} from './chart/chart-editor-fixture';

const apiState=vi.hoisted(()=>({list:vi.fn<() => Promise<ChartHistory>>(),get:vi.fn(async(...args:unknown[])=>{void args;return null as unknown;}),preflight:vi.fn<() => Promise<PreflightReport>>()}));
vi.mock('@/lib/api/research-chart-api', async (original) => {
 const { researchChartApi } = await original<typeof import('@/lib/api/research-chart-api')>();
 return { researchChartApi: { ...researchChartApi, list: apiState.list, get: apiState.get, preflight: apiState.preflight,
  draft: async () => ({ superseded: true, sequence: 0 }) } };
});
type Entry={base:{research:string};value:{title:string}};
let root:Root|undefined,container:HTMLDivElement,captured:{entries:Record<string,Entry>};
let profileSequence=0;
const key='chart:p1';
(globalThis as typeof globalThis & {IS_REACT_ACT_ENVIRONMENT:boolean}).IS_REACT_ACT_ENVIRONMENT=true;
function Editor({revision,project}:{revision:string;project:string}){
 const [title,setTitle]=useState('Saved chart title');
 useDesktopDraft('chart:'+project,project,{research:revision},{title},d=>setTitle(d.title));
 return <><output>{title}</output><button id="edit" onClick={()=>setTitle('UNSAVED title')}>Edit</button></>;
}
function Charts({project,revision}:{project:string;revision:string}){
 return <WithBar><WithChartEditor>{editor=><ResearchChartWorkspace projectId={project} editor={editor} revisionId={revision} pending={false}/>}</WithChartEditor></WithBar>;
}
function Scene({actual=false}:{actual?:boolean}){
 const [open,setOpen]=useState(true),[revision,setRevision]=useState('r1'),[project,setProject]=useState('p1');
 return <><button id="navigate" onClick={()=>setOpen(!open)}>Navigate</button><button id="switch" onClick={()=>setProject(project==='p1'?'p2':'p1')}>Switch</button><button id="revision" onClick={()=>setRevision('r2')}>Revision</button>{open?(actual?<Charts key={project} project={project} revision={revision}/>:<Editor key={project} project={project} revision={revision}/>):<p>Home</p>}</>;
}
async function setup(actual=false,initial:Record<string,unknown>|null=null){
 const profileId='navigation-test-'+(++profileSequence);
 Object.defineProperty(window,'labvizDesktop',{value:{profileId},configurable:true});
 Object.defineProperty(window,'labvizDesktopTransport',{value:{url:'http://127.0.0.1:52525/',token:'test-only',session:{initial:initial?{...initial,profileId}:null,warning:null}},configurable:true});
 window.labvizDesktopPending=()=>0;window.labvizDesktopFlushPreferences=async()=>{};
 vi.stubGlobal('fetch',vi.fn(async(url:URL,options:RequestInit)=>{
  if(String(url).endsWith('/session/checkpoint')){const value=JSON.parse(String(options.body));captured=value;return {ok:true,json:async()=>({checkpointId:value.checkpointId,saved:true})};}
  return {ok:true,json:async()=>({})};
 }));
 container=document.createElement('div');document.body.append(container);root=createRoot(container);
 const queryClient = new QueryClient({ defaultOptions: { queries: { gcTime: Infinity } } });
 await act(async()=>root!.render(<QueryClientProvider client={queryClient}><NextIntlClientProvider locale="en" timeZone="UTC" messages={en}><DesktopSession localRuntime><Scene actual={actual}/></DesktopSession></NextIntlClientProvider></QueryClientProvider>));
}
async function click(id:string){await act(async()=>container.querySelector<HTMLButtonElement>(id)!.click());}
async function save(){await act(async()=>window.labvizDesktopCheckpoint!('test-checkpoint'));}
beforeEach(()=>{vi.useRealTimers();apiState.list.mockResolvedValue({charts:[], later: 0});apiState.get.mockResolvedValue(null);apiState.get.mockClear();apiState.preflight.mockReset().mockResolvedValue({findings:[], warningCount:0, noteCount:0, widthMm:203.2, heightMm:139.7, unavailablePanels:[]});});
afterEach(async()=>{if(root)await act(async()=>root!.unmount());root=undefined;container?.remove();vi.unstubAllGlobals();});
it('preserves a draft and checkpoint across normal editor unmount and return',async()=>{
 await setup();await click('#edit');await save();expect(captured.entries[key].value.title).toBe('UNSAVED title');
 await click('#navigate');await save();expect(captured.entries[key].value.title).toBe('UNSAVED title');
 await click('#navigate');expect(container.querySelector('output')?.textContent).toBe('UNSAVED title');
 await new Promise(r=>setTimeout(r,260));await save();expect(captured.entries[key].value.title).toBe('UNSAVED title');
});
it('restores the actual scientific chart title after navigation',async()=>{
 await setup(true);await act(async()=>container.querySelector<HTMLElement>('[data-part="title"]')!.click());const input=container.querySelector<HTMLInputElement>('input[maxlength="160"]')!;
 await act(async()=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value')!.set!.call(input,'Actual unsaved title');input.dispatchEvent(new Event('input',{bubbles:true}));});
 await click('#navigate');await click('#navigate');
 await act(async()=>container.querySelector<HTMLElement>('[data-part="title"]')!.click());
 expect(container.querySelector<HTMLInputElement>('input[maxlength="160"]')!.value).toBe('Actual unsaved title');
 await new Promise(r=>setTimeout(r,260));await save();expect(captured.entries[key].value.title).toBe('Actual unsaved title');
});
it('retains the old draft and requires a decision if the saved revision changed',async()=>{
 await setup();await click('#edit');await click('#navigate');await click('#revision');await click('#navigate');
 expect(container.querySelector('output')?.textContent).toBe('Saved chart title');
 expect(container.querySelector('[data-testid="desktop-recovery-warning"]')).not.toBeNull();
 const resolve=Array.from(container.querySelectorAll('button')).find(b=>b.textContent==='Use current saved state')!;
 await act(async()=>resolve.click());await save();expect(captured.entries[key].base.research).toBe('r2');expect(captured.entries[key].value.title).toBe('Saved chart title');
});

it('keeps different projects isolated when switching away and back',async()=>{
 await setup();await click('#edit');await click('#switch');
 expect(container.querySelector('output')?.textContent).toBe('Saved chart title');
 await click('#switch');expect(container.querySelector('output')?.textContent).toBe('UNSAVED title');
 await new Promise(r=>setTimeout(r,260));await save();expect(captured.entries['chart:p1'].value.title).toBe('UNSAVED title');
 expect(captured.entries['chart:p2'].value.title).toBe('Saved chart title');
});
it('forgets only the explicitly deleted project and allows later checkpointing',async()=>{
 await setup();await click('#edit');await click('#switch');await click('#navigate');
 await act(async()=>forgetDesktopProject('p1'));await save();
 expect(captured.entries['chart:p1']).toBeUndefined();expect(captured.entries['chart:p2']).toBeDefined();
});
it('keeps the unsaved work of a deleted project out of the checkpoint, and gives it back with the project',async()=>{
 await setup();await click('#edit');await click('#switch');await click('#navigate');
 expect(hasUnsavedDrafts('p1')).toBe(true);
 await act(async()=>setAsideDesktopProject('p1'));await save();
 expect(captured.entries['chart:p1']).toBeUndefined();expect(hasUnsavedDrafts('p1')).toBe(false);
 await act(async()=>takeBackDesktopProject('p1'));await save();
 expect(captured.entries['chart:p1'].value.title).toBe('UNSAVED title');
 await act(async()=>{setAsideDesktopProject('p1');forgetDesktopProject('p1');takeBackDesktopProject('p1');});await save();
 expect(captured.entries['chart:p1']).toBeUndefined();
});
it('reloads saved chart pagination from the service instead of serializing result rows',async()=>{
 const chartId='chart-offset';
 apiState.list.mockResolvedValue({charts:[{id:chartId,revisionId:'r1',createdAt:'',spec:{kind:'grouped_strip',title:'Saved offset'}}],later:0});
 apiState.get.mockResolvedValue({id:chartId,revisionId:'r1',spec:{kind:'grouped_strip',title:'Saved offset',pairTimes:[],jitterSeed:'test',summary:'none',summaryUnit:'experimental_unit'},observations:300,excluded:0,groups:[],densityMethods:[],rows:[],sources:[],pairs:[],hasPlan:false,pairCount:0,offset:100,totalRows:300,resultSha256:'0123456789abcdef'});
 await setup(true,{format:'labviz-desktop-checkpoint-v1',route:'/workspace/p1',checkpointId:'old',entries:{'chart:p1':{version:1,projectId:'p1',base:{research:'r1'},value:{pointRendering:'auto',kind:'grouped_strip',title:'Unsaved offset',seed:'test',summary:'none',summaryUnit:'experimental_unit',first:'before',second:'after',bandwidth:'',scale:'equal_width',points:true,selectedChartId:chartId,selectedChartOffset:100}}}});
 expect(apiState.get).toHaveBeenCalledWith('p1',chartId,100);
 await act(async()=>container.querySelector<HTMLElement>('[data-part="title"]')!.click());
 expect(container.querySelector<HTMLInputElement>('input[maxlength="160"]')!.value).toBe('Unsaved offset');
 await new Promise(r=>setTimeout(r,260));await save();
 expect(captured.entries[key].value).not.toHaveProperty('rows');
 expect(captured.entries[key].value).toHaveProperty('selectedChartOffset',100);
});

it('places the saved chart preflight under the downloads, so that it moves none of them when it comes', async () => {
  const chartId = "chart-preflight";
  apiState.list.mockResolvedValue({ charts: [{
    id: chartId, revisionId: "r1", createdAt: "", spec: { kind: "grouped_strip", title: "Saved chart" },
  }], later: 0 });
  apiState.get.mockResolvedValue({
    id: chartId, revisionId: "r1", spec: { kind: "grouped_strip", title: "Saved chart", pairTimes: [],
      jitterSeed: "test", summary: "none", summaryUnit: "experimental_unit" },
    observations: 2, excluded: 0, groups: [], densityMethods: [], rows: [], sources: [], pairs: [],
    hasPlan: false, pairCount: 0, offset: 0, totalRows: 2, resultSha256: "0123456789abcdef",
  });
  let finish!: (report: PreflightReport) => void;
  apiState.preflight.mockReturnValue(new Promise(resolve => { finish = resolve; }));
  await setup(true);
  expect(apiState.preflight).not.toHaveBeenCalled();
  await act(async () => container.querySelector<HTMLButtonElement>('[data-testid="chart-result"] button[aria-expanded="false"]')!.click());
  expect(apiState.preflight).toHaveBeenCalledWith("p1", chartId, expect.any(AbortSignal));
  const png = container.querySelector<HTMLAnchorElement>('a[download][href*="/artifact/png"]')!;
  const tiff = Array.from(container.querySelectorAll('button')).find(button => button.textContent === "Download TIFF")!;
  expect(png.href).toContain(`/research/charts/${chartId}/artifact/png?download=true`);
  expect(tiff.disabled).toBe(false);
  expect(container.querySelector('section[aria-label="Figure preflight"]')).toBeNull();
  await act(async () => finish({
    findings: [{
      code: "sd-small-n", severity: "warning", panel: "A", measured: { minimum: 3 },
      en: "Some SD bars use very small samples.", zh: "部分 SD 误差线的样本量过小。",
    }],
    warningCount: 1, noteCount: 0, widthMm: 203.2, heightMm: 139.7, unavailablePanels: [],
  }));
  await vi.waitFor(() => expect(container.querySelector('section[aria-label="Figure preflight"]')).not.toBeNull());
  const panel = container.querySelector('section[aria-label="Figure preflight"]')!;
  expect(panel.textContent).toContain("Some SD bars use very small samples.");
  expect(panel.compareDocumentPosition(png) & Node.DOCUMENT_POSITION_PRECEDING).toBeTruthy();
  expect(tiff.disabled).toBe(false);
  const click = vi.fn((event: Event) => event.preventDefault());
  png.addEventListener("click", click);
  png.click();
  expect(click).toHaveBeenCalledOnce();
});

it("takes over the undo steps that a checkpoint of 2.6 kept with the settings", async () => {
  await setup(true);
  await act(async () => container.querySelector<HTMLElement>('[data-part="title"]')!.click());
  const input = () => container.querySelector<HTMLInputElement>('input[maxlength="160"]')!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input(), "Dose");
    input().dispatchEvent(new Event("input", { bubbles: true }));
  });
  await save();
  const checkpoint = JSON.parse(JSON.stringify(captured));
  const { value } = checkpoint.entries["chart:p1"];
  expect(value).not.toHaveProperty("history");
  // Its steps are whole settings, and stood beside those of the table.
  value.history = { undo: [{ label: { key: "title" }, patch: { ...value, title: "" }, size: 900 }], redo: [] };
  await act(async () => root!.unmount()); container.remove();
  await setup(true, checkpoint);
  await act(async () => container.querySelector<HTMLElement>('[data-part="title"]')!.click());
  expect(input().value).toBe("Dose");
  await act(async () => Array.from(container.querySelectorAll("button")).find((item) => item.getAttribute("aria-label") === "Undo: title")!.click());
  expect(input().value).toBe("");
});

it.each([
  ["bar_points", "none", "Bar with points", "Mean"],
  ["box_points", "median_iqr", "Box with points", "Median with interquartile range"],
  ["factor_strip", "mean_sd", "Grouped strip", "Mean ± SD"],
  ["factor_bar", "mean_ci95", "Grouped bar", "Mean with 95% t confidence interval"],
])("recovers the %s family and its effective summary", async (kind, summary, family, label) => {
  const value = { kind, summary, summaryUnit: "observation", title: "Draft", seed: "fixed",
    first: "before", second: "after", bandwidth: "", scale: "equal_width", points: true, pointRendering: "auto" };
  await setup(true, { format: "labviz-desktop-checkpoint-v1", route: "/workspace/p1", checkpointId: "draft",
    entries: { [key]: { version: 1, projectId: "p1", base: { research: "r1" }, value } } });
  expect(container.querySelector('[data-testid="chart-types"] [aria-pressed="true"]')?.textContent).toBe(family);
  if (kind.startsWith("factor_")) {
    // Its column can be named only in files; a table is of its type.
    expect(container.querySelector('[data-testid="chart-missing"]')?.textContent).toBe("Needs a grouped table");
    const generate = Array.from(container.querySelectorAll("button")).find((b) => b.textContent === "Save chart");
    expect(generate?.disabled).toBe(true);
  }
  await act(async () => container.querySelector<HTMLElement>('[data-part="summary"]')!.click());
  expect(Array.from(container.querySelectorAll('[role="combobox"]'), (node) => node.textContent)).toContain(label);
});
