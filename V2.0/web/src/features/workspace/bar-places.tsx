"use client";

import { createContext, useContext, useState, type ReactNode, type Ref } from "react";
import { createPortal } from "react-dom";

type Place = "tabs" | "state" | "actions";
const Places = createContext<Partial<Record<Place, HTMLElement | null>>>({});

/** A bar with places that the parts of the screen below fill, each with the controls of its own work. */
export function BarPlaces({ bar, children }: { bar: (places: Record<Place, Ref<HTMLDivElement>>) => ReactNode; children: ReactNode }) {
  const [tabs, setTabs] = useState<HTMLElement | null>(null);
  const [state, setState] = useState<HTMLElement | null>(null);
  const [actions, setActions] = useState<HTMLElement | null>(null);
  return <Places value={{ tabs, state, actions }}>{bar({ tabs: setTabs, state: setState, actions: setActions })}{children}</Places>;
}

export function InBar({ place, children }: { place: Place; children: ReactNode }) {
  const target = useContext(Places)[place];
  return target ? createPortal(children, target) : null;
}
