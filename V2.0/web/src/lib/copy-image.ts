/** The desktop's own window has the clipboard behind its private bridge; what it wrote is read back there. */
async function copyOnDesktop({ url, token }: { url: string; token: string }, picture: Blob): Promise<boolean> {
  try {
    const response = await fetch(new URL("/clipboard/image", url), {
      method: "POST", headers: { "Content-Type": "image/png", "X-LabViz-Desktop": token },
      body: picture, signal: AbortSignal.timeout(15_000),
    });
    if (!response.ok) return false;
    const result = await response.json();
    return result.copied === true && result.verified === true;
  } catch { return false; }
}

/**
 * Puts a PNG on the clipboard; false when the clipboard does not take it. A picture that could not
 * be made rejects. Call it in the click itself: the browser is given the promise, because the click
 * no longer counts once the picture is there.
 */
export async function copyImage(picture: Promise<Blob>): Promise<boolean> {
  const desktop = window.labvizDesktopTransport;
  if (desktop) return copyOnDesktop(desktop, await picture);
  let copied = false;
  try {
    await navigator.clipboard.write([new ClipboardItem({ "image/png": picture })]);
    copied = true;
  } catch { /* Refused, or not offered at all; a picture that failed is told by the next line. */ }
  await picture;
  return copied;
}
