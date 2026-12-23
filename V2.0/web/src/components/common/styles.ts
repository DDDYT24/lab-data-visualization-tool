/** The spring of the approved design, for things that answer the pointer. */
export const spring = "linear(0,.02 2%,.36 17%,.79 32%,.98 44%,1.035 55%,1.025 66%,1 84%,1)";
export const moves = `transform 260ms ${spring}, opacity 150ms, background-color 150ms, border-color 150ms`;
/** Spread last: it also takes back what hovering and pressing move. */
export const still = { "@media (prefers-reduced-motion: reduce)": { transition: "none", animation: "none", "&, &:hover, &:active": { transform: "none" } } };
export const focusRing = { outline: "2px solid", outlineColor: "primary.main", outlineOffset: 2 };
/** Read aloud, not shown. */
export const unseen = { position: "absolute", width: "1px", height: "1px", overflow: "hidden", clipPath: "inset(50%)", whiteSpace: "nowrap" };
/** Tabs as one track with the chosen part raised on it. */
export const segments = {
  minHeight: 34, flex: "none", p: "2px", borderRadius: "9px", bgcolor: "action.selected",
  "& .MuiTabs-list": { position: "relative", zIndex: 1 },
  "& .MuiTab-root": { minHeight: 30, minWidth: 0, px: 1.75, py: 0, borderRadius: "7px", zIndex: 1, color: "text.secondary", textTransform: "none", fontSize: "0.875rem", transition: "color 150ms", "&.Mui-selected": { color: "text.primary", fontWeight: 600 }, "&.Mui-focusVisible": { ...focusRing, outlineOffset: -2 } },
  "& .MuiTabs-indicator": { height: 1, borderRadius: "7px", zIndex: 0, bgcolor: "background.paper", boxShadow: "0 1px 2px rgb(0 0 0 / 0.14)", transition: `left 260ms ${spring}, width 260ms ${spring}`, "@media (prefers-reduced-motion: reduce)": { transition: "none" } },
} as const;
