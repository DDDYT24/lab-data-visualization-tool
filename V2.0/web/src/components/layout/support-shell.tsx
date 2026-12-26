import { Box } from "@mui/material";
import type { ReactNode } from "react";

import { BAR_HEIGHT } from "./app-header";

export function SupportShell({ children }: { children: ReactNode }) {
  return <Box sx={{ minHeight: `calc(100vh - ${BAR_HEIGHT}px)`, width: "100%", maxWidth: 1440, mx: "auto", px: { xs: 2, md: 4 }, py: { xs: 3, md: 4 } }}>{children}</Box>;
}
