"use client";

import { useId, useState, type ReactNode } from "react";
import { Box, ButtonBase, Collapse, Typography } from "@mui/material";
import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";

import { focusRing, moves } from "@/components/common/styles";

/** What is rarely needed, behind its name. It begins open where something in it is in use. */
export function Fold({ label, open: used = false, children }: { label: string; open?: boolean; children: ReactNode }) {
  const [chosen, setChosen] = useState<boolean | null>(null);
  const open = chosen ?? used;
  const id = useId();
  return <Box>
    <ButtonBase disableRipple aria-expanded={open} aria-controls={id} onClick={() => setChosen(!open)}
      sx={{ width: 1, minHeight: 36, px: 0.75, justifyContent: "space-between", borderRadius: 1, transition: "background-color 150ms", "&:hover": { bgcolor: "action.hover" }, "&:focus-visible": focusRing }}>
      <Typography component="span" variant="body2" color="text.secondary">{label}</Typography>
      <ExpandMoreRoundedIcon fontSize="small" sx={{ color: "text.secondary", transform: open ? "rotate(180deg)" : "none", transition: moves, "@media (prefers-reduced-motion: reduce)": { transition: "none" } }} />
    </ButtonBase>
    <Collapse id={id} in={open} timeout={200} unmountOnExit onEntered={(node) => node.scrollIntoView?.({ block: "nearest", behavior: window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" })}
      sx={{ "@media (prefers-reduced-motion: reduce)": { transition: "none !important" } }}>{children}</Collapse>
  </Box>;
}
