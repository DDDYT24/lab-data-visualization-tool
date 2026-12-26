"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSyncExternalStore } from "react";
import { z } from "zod";

export const REPOSITORY = "https://github.com/DDDYT24/lab-data-visualization-tool";

const refusalSchema = z.object({ code: z.string(), message: z.object({ en: z.string(), zh: z.string() }) });
const statusSchema = z.object({
  version: z.string(), automatic: z.boolean(), checking: z.boolean(),
  result: z.discriminatedUnion("outcome", [
    z.object({ outcome: z.literal("current") }),
    z.object({ outcome: z.literal("newer"), version: z.string(), published: z.iso.date(), url: z.string().startsWith(`${REPOSITORY}/releases/tag/`) }),
    z.object({ outcome: z.literal("failed"), problem: refusalSchema }),
  ]).nullable(),
});
export type UpdateStatus = z.infer<typeof statusSchema>;
type Words = z.infer<typeof refusalSchema>["message"];

/** A refusal of the desktop runtime, in its own words. */
export class UpdateError extends Error {
  constructor(readonly words: Words | null) { super(words?.en ?? "The update check did not answer."); }
}

/** Only the desktop runtime since V2.7 can ask; the page itself never does. */
const bridge = () => {
  const desktop = window.labvizDesktopTransport as (NonNullable<Window["labvizDesktopTransport"]> & { updates?: boolean }) | undefined;
  return desktop?.updates ? desktop : undefined;
};
const never = () => () => {};

async function call(route: "" | "/check" | "/automatic", body?: object): Promise<UpdateStatus> {
  const { url, token } = bridge()!;
  const response = await fetch(new URL(`/updates${route}`, url), {
    method: route ? "POST" : "GET", headers: { "Content-Type": "application/json", "X-LabViz-Desktop": token },
    body: body && JSON.stringify(body), signal: AbortSignal.timeout(60_000),
  }).catch(() => { throw new UpdateError(null); });
  const value: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new UpdateError(refusalSchema.safeParse(value).data?.message ?? null);
  const status = statusSchema.safeParse(value);
  if (!status.success) throw new UpdateError(null);
  return status.data;
}

const KEY = ["updates"];

/** What is known of newer versions. Reading it asks nobody unless the user has turned that on. */
export function useUpdates() {
  const available = useSyncExternalStore(never, () => !!bridge(), () => false);
  const client = useQueryClient();
  const { data: status, isLoading: loading } = useQuery({
    queryKey: KEY, queryFn: () => call(""), enabled: available, retry: false,
    // The runtime decides when a day is over; a window left open for weeks has to give it the occasion.
    refetchInterval: ({ state: { data } }) => data?.checking ? 1000 : data?.automatic ? 3_600_000 : false,
  });
  const onSuccess = async (next: UpdateStatus) => { await client.cancelQueries({ queryKey: KEY }); client.setQueryData(KEY, next); };
  const check = useMutation({ mutationFn: () => call("/check"), onSuccess });
  const automatic = useMutation({
    mutationFn: (on: boolean) => call("/automatic", { automatic: on }),
    onSuccess: async (next) => { await onSuccess(next); void client.invalidateQueries({ queryKey: KEY }); },
  });
  return { available, loading, status, check, automatic };
}
