import { z } from "zod";

const spaceSchema = z.object({
  totalBytes: z.number(),
  copies: z.array(z.object({
    id: z.string(), reason: z.enum(["upgrade", "user", "backup", "set-aside", "unfinished"]),
    createdUtcSeconds: z.number(), bytes: z.number(),
  })),
});
export type DesktopSpace = z.infer<typeof spaceSchema>;
export type SavedCopy = DesktopSpace["copies"][number];

async function call(route: "space" | "delete-copy", body?: object): Promise<DesktopSpace> {
  const { url, token } = window.labvizDesktopTransport!;
  const response = await fetch(new URL(`/maintenance/${route}`, url), {
    method: body ? "POST" : "GET", headers: { "Content-Type": "application/json", "X-LabViz-Desktop": token },
    // A copy of some gigabytes takes a while to delete.
    body: body && JSON.stringify(body), signal: AbortSignal.timeout(300_000),
  });
  if (!response.ok) throw new Error(`The desktop runtime answered ${response.status}.`);
  return spaceSchema.parse(await response.json());
}

export const readSpace = () => call("space");
export const deleteCopy = (id: string) => call("delete-copy", { id });
