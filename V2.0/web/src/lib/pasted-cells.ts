import { clipboardCells, withHeldNumbers, type HeldNumber } from "@/domain/table-draft";

/**
 * The cells of a paste. Excel's text has the digits its cells show; the desktop program reads the
 * others from the clipboard, which a browser does not let a page do. Without an answer (a browser, a
 * range of another program, Excel closed since) the cells are the ones shown.
 * `names`: the first row names the columns.
 */
export async function pastedCells(text: string, names: boolean): Promise<string[][]> {
  const cells = clipboardCells(text);
  const desktop = window.labvizDesktopTransport;
  if (!desktop) return cells;
  try {
    const response = await fetch(new URL("/clipboard/numbers", desktop.url), {
      method: "POST", headers: { "Content-Type": "text/plain", "X-LabViz-Desktop": desktop.token },
      body: text, signal: AbortSignal.timeout(20_000),
    });
    if (!response.ok) return cells;
    const { numbers } = await response.json() as { numbers: HeldNumber[] };
    return withHeldNumbers(cells, numbers, names);
  } catch { return cells; }
}
