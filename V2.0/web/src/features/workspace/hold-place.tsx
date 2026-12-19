"use client";

import { Component, createRef, type ReactNode } from "react";

/**
 * Keeps the fields below its children where they are on the screen when the children grow, shrink,
 * come or go, as long as the focus is down there. A class, because only
 * getSnapshotBeforeUpdate sees the page as it was before the change.
 */
export class HoldPlace extends Component<{ children: ReactNode }> {
  private readonly box = createRef<HTMLDivElement>();

  getSnapshotBeforeUpdate(): number | null {
    const box = this.box.current!, focused = document.activeElement;
    // An open menu is at the end of the page, so choosing from one counts as being below.
    return focused && !box.contains(focused) && box.compareDocumentPosition(focused) & Node.DOCUMENT_POSITION_FOLLOWING ? box.getBoundingClientRect().bottom : null;
  }

  componentDidUpdate(_props: unknown, _state: unknown, before: number | null) {
    const moved = before === null ? 0 : this.box.current!.getBoundingClientRect().bottom - before;
    if (moved) window.scrollBy({ top: moved, behavior: "instant" });
  }

  render() { return <div ref={this.box}>{this.props.children}</div>; }
}
