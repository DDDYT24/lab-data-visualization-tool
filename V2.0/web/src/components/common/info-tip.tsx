"use client";

import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";
import { IconButton, Tooltip } from "@mui/material";
import type { ReactNode } from "react";

/**
 * Detail a screen does not show by default. The icon is a button, so it takes focus and opens
 * the tip from the keyboard; `label` names it, and the tip describes it to screen readers.
 * Touch opens it at once. `contextual-tip.tsx` is a dismissible banner, not this.
 */
export function InfoTip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Tooltip title={children} describeChild enterTouchDelay={0} leaveTouchDelay={6000} arrow
      slotProps={{ tooltip: { sx: { maxWidth: 380, fontSize: "0.8125rem", lineHeight: 1.5, p: 1.25 } } }}>
      <IconButton size="small" aria-label={label} sx={{ color: "text.secondary" }}>
        <InfoOutlinedIcon fontSize="small" />
      </IconButton>
    </Tooltip>
  );
}
