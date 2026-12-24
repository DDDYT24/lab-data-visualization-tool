"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSyncExternalStore } from "react";
import { z } from "zod";

/** The words of the desktop runtime for what went wrong, in both languages. */
const problemSchema = z.object({ code: z.string(), message: z.object({ en: z.string(), zh: z.string() }) });
const linkSchema = z.object({
  id: z.string(), projectId: z.string(), name: z.string(),
  state: z.enum(["checking", "linked", "changed", "not-found", "unreadable"]),
  problem: problemSchema.nullable(),
  // The last finished save, which stays while the file is away or locked.
  copy: z.object({ sha256: z.string(), size: z.number(), savedUtcSeconds: z.number() }).nullable(),
  taken: z.string().nullable(),
});
const listSchema = z.object({ canChoose: z.boolean(), problem: problemSchema.nullable(), links: z.array(linkSchema) });
const chosenSchema = z.object({ link: linkSchema.nullable() });
export type WorkbookLink = z.infer<typeof linkSchema>;
type LinkList = z.infer<typeof listSchema>;
type Words = z.infer<typeof problemSchema>["message"];

/** A refusal of the desktop runtime, in its own words; none when it did not answer. */
export class WorkbookLinkError extends Error {
  constructor(readonly words: Words | null, readonly code = "no-answer") { super(words?.en ?? "The linked workbook did not answer."); }
}

/** Only the desktop program since V2.7 can follow a file; a page knows no more of it than its name. */
const bridge = () => {
  const desktop = window.labvizDesktopTransport as (NonNullable<Window["labvizDesktopTransport"]> & { workbookLinks?: { canChoose: boolean } }) | undefined;
  return desktop?.workbookLinks?.canChoose ? desktop : undefined;
};
const never = () => () => {};

async function ask(route: string, body?: object, signal?: AbortSignal): Promise<Response> {
  const desktop = bridge();
  if (!desktop) throw new WorkbookLinkError(null);
  const response = await fetch(new URL(`/workbook-links${route}`, desktop.url), {
    method: body ? "POST" : "GET", headers: { "Content-Type": "application/json", "X-LabViz-Desktop": desktop.token },
    body: body && JSON.stringify(body), signal,
  }).catch((cause: unknown) => { if (signal?.aborted) throw cause; throw new WorkbookLinkError(null); });
  if (response.ok) return response;
  const refusal = problemSchema.safeParse(await response.json().catch(() => null));
  throw refusal.success ? new WorkbookLinkError(refusal.data.message, refusal.data.code) : new WorkbookLinkError(null);
}
async function answer<T>(schema: z.ZodType<T>, response: Promise<Response>): Promise<T> {
  const parsed = schema.safeParse(await (await response).json().catch(() => null));
  if (!parsed.success) throw new WorkbookLinkError(null);
  return parsed.data;
}

/** The newest finished save of a linked workbook. */
export async function workbookFile(link: WorkbookLink, signal?: AbortSignal): Promise<File> {
  return new File([await (await ask(`/${link.id}/content`, undefined, signal)).blob()], link.name);
}
/** Tell the program that the project holds this version now. */
export async function workbookTaken(id: string, sha256: string) { await ask("/take", { id, sha256 }); }

/** The workbooks a project is linked to, looked at every two seconds while there is one. */
export function useWorkbookLinks(projectId: string) {
  const available = useSyncExternalStore(never, () => !!bridge(), () => false);
  const client = useQueryClient();
  const queryKey = ["workbook-links", projectId];
  const { data, error } = useQuery({
    queryKey, enabled: available, retry: false,
    queryFn: ({ signal }) => answer(listSchema, ask("?" + new URLSearchParams({ projectId }).toString(), undefined, AbortSignal.any([signal, AbortSignal.timeout(15_000)]))),
    // While Excel is in front this window is not, and a save is to be told all the same.
    refetchInterval: ({ state }) => state.data?.links.length || state.error ? 2000 : false, refetchIntervalInBackground: true,
  });
  const put = async (change: (links: WorkbookLink[]) => WorkbookLink[]) => {
    await client.cancelQueries({ queryKey });
    client.setQueryData<LinkList>(queryKey, (old) => ({ canChoose: true, problem: null, ...old, links: change(old?.links ?? []) }));
    void client.invalidateQueries({ queryKey });
  };
  // No time limit: the answer comes when the user closes the dialog.
  const choose = useMutation({
    mutationFn: async (locate?: WorkbookLink) => (await answer(chosenSchema, locate ? ask("/locate", { id: locate.id }) : ask("/choose", { projectId }))).link,
    onSuccess: (link) => link && put((links) => [...links.filter(({ id }) => id !== link.id), link]),
  });
  const unlink = useMutation({
    mutationFn: async (link: WorkbookLink) => { await ask("/unlink", { id: link.id }); },
    onSuccess: (_, link) => put((links) => links.filter(({ id }) => id !== link.id)),
  });
  return { available, links: data?.links ?? [], problem: data?.problem ?? null, error, choose, unlink };
}
