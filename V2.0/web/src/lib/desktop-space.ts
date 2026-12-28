import { z } from "zod";

const spaceSchema = z.object({
  totalBytes: z.number(),
  copies: z.array(z.object({
    id: z.string(), reason: z.enum(["upgrade", "user", "backup", "set-aside", "unfinished", "daily"]),
    createdUtcSeconds: z.number(), bytes: z.number(),
  })),
});
export type DesktopSpace = z.infer<typeof spaceSchema>;
export type SavedCopy = DesktopSpace["copies"][number];

const dailySchema = z.object({
  /** The folder the user chose; null for the one inside the data of LabViz. */
  folder: z.string().nullable(),
  problem: z.enum(["database-damaged", "folder-missing", "storage-full", "backup-failed"]).nullable(),
  copies: z.array(z.object({ id: z.string(), createdUtcSeconds: z.number(), checkedUtcSeconds: z.number(), complete: z.boolean() })),
  canChoose: z.boolean(),
});
export type DailyCopies = z.infer<typeof dailySchema>;

const operationSchema = z.object({ requestId: z.string(), state: z.enum(["waiting", "completed", "failed"]), code: z.string().optional() });
const statusSchema = z.object({ operation: operationSchema.nullable() });

async function call<Answer>(route: string, answer: z.ZodType<Answer>, body?: object, timeout: number | null = 300_000): Promise<Answer> {
  const { url, token } = window.labvizDesktopTransport!;
  const response = await fetch(new URL(`/maintenance/${route}`, url), {
    method: body ? "POST" : "GET", headers: { "Content-Type": "application/json", "X-LabViz-Desktop": token },
    // A copy of some gigabytes takes a while to delete.
    body: body && JSON.stringify(body), signal: timeout ? AbortSignal.timeout(timeout) : undefined,
  });
  if (!response.ok) throw new Error(`The desktop runtime answered ${response.status}.`);
  return answer.parse(await response.json());
}

export const readSpace = () => call("space", spaceSchema);
export const deleteCopy = (id: string) => call("delete-copy", spaceSchema, { id });

export const readDaily = () => call("daily", dailySchema);
/** Opens the window's own dialog, which may stay open for as long as the user likes. */
export const chooseDailyFolder = (own: boolean) => call("daily-folder", dailySchema, { own }, null);
/** The program saves the drafts, exchanges the data and opens again; until then the operation waits. */
export const goBackTo = (copy: string) => call("submit", operationSchema, { action: "go-back", copy });
export const readOperation = async () => (await call("status", statusSchema)).operation;
