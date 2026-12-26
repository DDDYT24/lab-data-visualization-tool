import { z } from "zod";

/** A list of saved work. An entry with a kind or a field unknown here was saved by a later version: it is counted, and hides none of the others. */
export const savedList = <Item extends z.ZodType>(item: Item) => z.array(z.unknown()).transform((entries) => {
  const known = entries.flatMap((entry) => { const read = item.safeParse(entry); return read.success ? [read.data] : []; });
  return { known, later: entries.length - known.length };
});
