import type { ReactNode } from "react";

import { BarPlaces } from "./bar-places";

/** A bar for the parts of the screen that a test shows without it. */
export function WithBar({ children }: { children: ReactNode }) {
  return <BarPlaces bar={({ tabs, state, actions }) => <header><div ref={tabs} /><div ref={state} /><div ref={actions} /></header>}>{children}</BarPlaces>;
}
