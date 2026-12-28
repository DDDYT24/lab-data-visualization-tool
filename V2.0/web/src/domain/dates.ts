/** A date on an axis: the days since 1970-01-01 of the calendar as it is written, without a time zone. */
const DAY = 86_400_000;

/** As the API writes it: 2026-03-04, with the time only where there is one. */
export function dateText(days: number): string {
  const text = new Date(Math.round(days * DAY)).toISOString();
  const [day, time] = [text.slice(0, 10), text.slice(11, 23).replace(/(:00)?\.000$|0+$/, "")];
  return time === "00:00" ? day : `${day} ${time}`;
}

/** The date that was typed, its year first; null when it is none. */
export function typedDate(text: string): number | null {
  const found = /^([1-9]\d{3})-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d{1,3})?))?)?$/.exec(text.trim());
  if (!found) return null;
  const [year, month, day, hour, minute, second] = found.slice(1).map((part) => Number(part ?? 0)) as [number, number, number, number, number, number];
  const time = Date.UTC(year, month - 1, day, hour, minute) + Math.round(second * 1000), read = new Date(time);
  // The 30th of February would be the 2nd of March.
  const same = read.getUTCMonth() === month - 1 && read.getUTCDate() === day && hour < 24 && minute < 60 && second < 60;
  return same ? time / DAY : null;
}
