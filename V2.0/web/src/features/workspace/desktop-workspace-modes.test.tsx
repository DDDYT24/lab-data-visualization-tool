// @vitest-environment jsdom
import React, {act} from 'react';
import {createRoot, type Root} from 'react-dom/client';
import {QueryClient, QueryClientProvider} from '@tanstack/react-query';
import {afterEach, beforeEach, expect, it, vi} from 'vitest';
import {useWorkspaceStore} from '@/lib/workspace-store';

import {WorkspaceScreen} from './workspace-screen';

const state=vi.hoisted(()=>({research:true,mounts:[] as string[],job:null as {stage:string;errorCode?:string;message?:string}|null,loadStatus:'ready',file:true,
  /** The draft of the quick plot that comes back, and the last one written. */
  quickPlot:null as object|null,written:{} as {unsaved?:boolean}}));
// Texts are their keys; of the service errors only processing-interrupted has one here.
vi.mock('next-intl',()=>({useLocale:()=> 'en',useTranslations:()=>Object.assign((key:string)=>key,{has:(key:string)=>key==='processing-interrupted'})}));
vi.mock('next/navigation',()=>({usePathname:()=>'/workspace/p1',useRouter:()=>({refresh(){}})}));
vi.mock('next/dynamic',async()=>{
  const React=await import('react');
  return {default:(load:()=>Promise<React.ComponentType>)=>{
    const Component=React.lazy(async()=>({default:await load()}));
    return function Dynamic(props:object){return <React.Suspense><Component {...props}/></React.Suspense>;};
  }};
});
vi.mock('./use-workspace-project',()=>({useWorkspaceProject:()=>({job:state.job,loadStatus:state.loadStatus,preview:state.file?{}:null,quality:state.file?{}:null,uploading:false})}));
vi.mock('./classic/workflow-stepper',()=>({WorkflowStepper:()=>null}));
vi.mock('@/components/layout/desktop-session',async()=>{
  const React=await import('react');
  return {useDesktopDraft:(key:string,_project:unknown,_base:unknown,value:object,restore:(value:unknown)=>void,ready:boolean)=>{
    const done=React.useRef(false);
    React.useEffect(()=>{
      if(key.startsWith('workspace:')){
        state.written=value;
        if(state.quickPlot&&ready&&!done.current){done.current=true;restore({...value,...state.quickPlot});}
      }
      if(key.startsWith('navigation:')&&ready&&!done.current){
        done.current=true;
        restore({researchTask:'figures',researchMode:state.research,researchOpened:true,quickPlotOpened:true});
      }
    });
  }};
});
vi.mock('./classic/chart-step',async()=>{
  const React=await import('react');
  return {ChartStep:function Chart(){React.useEffect(()=>{state.mounts.push('quick');},[]);return <div data-testid="quick-editor"/>;}};
});
vi.mock('./research-workspace',async()=>{
  const React=await import('react');
  return {ResearchWorkspace:function Research(){React.useEffect(()=>{state.mounts.push('research');},[]);return <div data-testid="research-editor"/>;}};
});
let root:Root|undefined,container:HTMLDivElement;
(globalThis as typeof globalThis & {IS_REACT_ACT_ENVIRONMENT:boolean}).IS_REACT_ACT_ENVIRONMENT=true;
beforeEach(()=>{state.mounts=[];state.job=null;state.loadStatus='ready';state.file=true;state.quickPlot=null;useWorkspaceStore.setState({projectId:'p1',currentRevisionId:'r1',currentStep:'chart'});});
afterEach(async()=>{if(root)await act(async()=>root!.unmount());root=undefined;container?.remove();});
const client=new QueryClient();
const screen=(shown:React.ReactNode)=><QueryClientProvider client={client}>{shown}</QueryClientProvider>;
async function render(research:boolean){
  state.research=research;container=document.createElement('div');document.body.append(container);root=createRoot(container);
  await act(async()=>{root!.render(screen(<WorkspaceScreen initialProjectId="p1" initialResearchMode={research}/>));});
}
/** The way back stands in the menu of the bar. */
async function backToQuickPlot(){
  await act(async()=>container.querySelector<HTMLElement>('button[aria-label="menu"]')!.click());
  const item=[...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find(item=>item.textContent==='backToQuickPlot');
  expect(item).toBeDefined();await act(async()=>item!.click());
}
async function click(text:string){const b=[...container.querySelectorAll('button')].find(b=>b.textContent===text);expect(b).toBeDefined();await act(async()=>b!.click());}
it('does not mount the parked quick plot during research recovery, but opens it on request',async()=>{
  await render(true);expect(state.mounts).toEqual(['research']);expect(container.querySelector('[data-testid="quick-editor"]')).toBeNull();
  await backToQuickPlot();expect(state.mounts).toEqual(['research','quick']);
  await click('researchWorkspace');expect(state.mounts).toEqual(['research','quick']);
});
it('does not mount parked research during quick plot recovery, but preserves it after opening',async()=>{
  await render(false);expect(state.mounts).toEqual(['quick']);expect(container.querySelector('[data-testid="research-editor"]')).toBeNull();
  await click('researchWorkspace');expect(state.mounts).toEqual(['quick','research']);
  await backToQuickPlot();expect(state.mounts).toEqual(['quick','research']);
});
it.each([[true,true],[undefined,true],[false,false]])('keeps saying of a restored quick plot with unsaved = %s whether it may be unsaved, before it is opened',async(unsaved,kept)=>{
  state.quickPlot={unsaved,issueActions:{}};await render(true);
  expect(state.mounts).toEqual(['research']);expect(state.written.unsaved).toBe(kept);
  await backToQuickPlot();expect(state.written.unsaved).toBe(true);
});
it('opens a project without a file in the research workspace and offers no quick plot',async()=>{
  state.file=false;await render(false);
  expect(state.mounts).toEqual(['research']);
  await act(async()=>container.querySelector<HTMLElement>('button[aria-label="menu"]')!.click());
  expect([...document.querySelectorAll('[role="menuitem"]')].map(item=>item.textContent)).not.toContain('backToQuickPlot');
});
it('mounts research only after the upload job has ended',async()=>{
  state.job={stage:'parsing'};await render(true);expect(state.mounts).toEqual([]);
  state.job={stage:'ready'};await act(async()=>{root!.render(screen(<WorkspaceScreen initialProjectId="p1" initialResearchMode/>));});
  expect(state.mounts).toEqual(['research']);
});
it('words a failed upload job by its code and keeps the API message of a classic code',async()=>{
  state.loadStatus='error';state.job={stage:'failed',errorCode:'processing-interrupted',message:'Processing was interrupted.'};await render(false);
  expect(container.textContent).toContain('processing-interrupted');expect(container.textContent).not.toContain('Processing was interrupted.');
  state.job={stage:'failed',errorCode:'unreadable-file',message:'The file could not be read.'};
  await act(async()=>{root!.render(screen(<WorkspaceScreen initialProjectId="p1" initialResearchMode={false}/>));});
  expect(container.textContent).toContain('The file could not be read.');
});
