/** The spring of the approved design, for things that answer the pointer. */
export const spring = "linear(0,.02 2%,.36 17%,.79 32%,.98 44%,1.035 55%,1.025 66%,1 84%,1)";
export const moves = `transform 260ms ${spring}, opacity 150ms, background-color 150ms, border-color 150ms`;
/** Spread last: it also takes back what hovering and pressing move. */
export const still = { "@media (prefers-reduced-motion: reduce)": { transition: "none", animation: "none", "&, &:hover, &:active": { transform: "none" } } };
export const focusRing = { outline: "2px solid", outlineColor: "primary.main", outlineOffset: 2 };
/** Read aloud, not shown. */
export const unseen = { position: "absolute", width: "1px", height: "1px", overflow: "hidden", clipPath: "inset(50%)", whiteSpace: "nowrap" };
