import { Box, Stack, Typography } from "@mui/material";
import type { ReactNode } from "react";

import { InfoTip } from "@/components/common/info-tip";

type SettingsRowProps = {
  title: string;
  description?: string;
  /** Detail behind an icon, where the title says enough. */
  info?: string;
  control: ReactNode;
};

export function SettingsRow({ title, description, info, control }: SettingsRowProps) {
  return (
    <Stack
      direction={{ xs: "column", sm: "row" }}
      spacing={2}
      sx={{
        alignItems: { sm: "center" },
        justifyContent: "space-between",
        py: 2,
      }}
    >
      <Box sx={{ maxWidth: 620 }}>
        <Typography component="div" sx={{ fontWeight: 700 }} variant="body2">
          {title}{info && <InfoTip label={title}>{info}</InfoTip>}
        </Typography>
        {description && <Typography color="text.secondary" sx={{ mt: 0.5 }} variant="body2">
          {description}
        </Typography>}
      </Box>
      <Box sx={{ flex: "0 0 auto", minWidth: { sm: 220 } }}>{control}</Box>
    </Stack>
  );
}
