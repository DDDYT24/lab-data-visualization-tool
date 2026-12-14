import { LinearProgress } from "@mui/material";

export function GenerationProgress({ label }: { label: string }) {
  return <LinearProgress aria-label={label} sx={{
    "@media (prefers-reduced-motion: reduce)": {
      "& .MuiLinearProgress-bar": { animation: "none", transform: "none", left: 0, width: "35%" },
      "& .MuiLinearProgress-bar2": { display: "none" },
    },
  }} />;
}
