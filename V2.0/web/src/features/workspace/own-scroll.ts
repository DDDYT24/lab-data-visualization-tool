/** What a column beside the figure can be high: the window less the bar and the room around. */
export const COLUMN_HEIGHT = "calc(100vh - 68px)";
/** A column beside the figure keeps its place under the bar, with a scroll of its own. */
export const ownScroll = { position: "sticky", top: 56, maxHeight: COLUMN_HEIGHT, overflowY: "auto", scrollbarWidth: "thin" } as const;
