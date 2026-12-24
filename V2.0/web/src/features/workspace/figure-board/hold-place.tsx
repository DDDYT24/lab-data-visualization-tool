"use client";

import { Component, createRef, type ReactNode } from "react";

/** What is in use, and where it was on the screen. */
type Held = { top: () => number; before: number };

/**
 * Keeps what is being used where it is on the screen when something above it grows, shrinks, comes
 * or goes: the fields below its children while the focus is down there, or the part of its children
 * marked `data-hold-place` while the focus is in it. A class, because only getSnapshotBeforeUpdate
 * sees the page as it was before the change.
 */
export class HoldPlace extends Component<{ children: ReactNode }> {
  private readonly box = createRef<HTMLDivElement>();

  getSnapshotBeforeUpdate(): Held | null {
    const box = this.box.current!, focused = document.activeElement;
    if (!focused) return null;
    const own = box.contains(focused) ? focused.closest("[data-hold-place]") : null;
    // An open menu is at the end of the page, so choosing from one counts as being below.
    const below = !box.contains(focused) && box.compareDocumentPosition(focused) & Node.DOCUMENT_POSITION_FOLLOWING;
    const top = own ? () => own.getBoundingClientRect().top : below ? () => box.getBoundingClientRect().bottom : null;
    return top && { top, before: top() };
  }

  componentDidUpdate(_props: unknown, _state: unknown, held: Held | null) {
    const moved = held ? held.top() - held.before : 0;
    if (moved) window.scrollBy({ top: moved, behavior: "instant" });
  }

  render() { return <div ref={this.box}>{this.props.children}</div>; }
}
