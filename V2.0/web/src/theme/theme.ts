"use client";

import type { PaletteMode } from "@mui/material";
import { alpha, createTheme } from "@mui/material/styles";

export const chartPalette = [
  "#2563EB",
  "#0F766E",
  "#C2415C",
  "#7C3AED",
  "#8F5B10",
  "#137C8B",
] as const;

/** Marks what is chosen on a figure, whose paper is white in both themes. */
export const paperAccent = "#1565c0";

export const neutralDarkPalette = {
  background: "#212121",
  border: "#424242",
  surface: "#2F2F2F",
  text: "#ECECEC",
  textSecondary: "#B4B4B4",
} as const;

export function createLabvizTheme(mode: PaletteMode) {
  const dark = mode === "dark";
  const actionContrastText = dark ? "#0D0D0D" : "#FFFFFF";
  return createTheme({
  cssVariables: {
    cssVarPrefix: "labviz",
  },
  palette: {
    mode,
    primary: {
      main: dark ? neutralDarkPalette.text : "#17191B",
      dark: dark ? "#D1D1D1" : "#33383C",
      light: dark ? neutralDarkPalette.border : "#E9ECEE",
      contrastText: actionContrastText,
    },
    secondary: {
      main: dark ? neutralDarkPalette.textSecondary : "#0F766E",
      dark: dark ? "#D1D1D1" : "#0B5F59",
      light: dark ? neutralDarkPalette.surface : "#E8F5F2",
      contrastText: actionContrastText,
    },
    background: {
      default: dark ? neutralDarkPalette.background : "#F2F4F5",
      paper: dark ? neutralDarkPalette.surface : "#FFFFFF",
    },
    text: {
      primary: dark ? neutralDarkPalette.text : "#16181A",
      secondary: dark ? neutralDarkPalette.textSecondary : "#5A6065",
    },
    divider: dark ? neutralDarkPalette.border : "#DDE1E4",
    success: {
      main: dark ? "#19C37D" : "#1B6848",
      dark: dark ? "#4DD8A0" : "#145038",
      light: dark ? "#18392E" : "#E9F6EF",
      contrastText: actionContrastText,
    },
    warning: {
      main: dark ? "#F4AC36" : "#8F5B10",
      light: dark ? "#43351F" : "#FFF6E5",
      contrastText: dark ? "#0D0D0D" : "#FFFFFF",
    },
    error: {
      main: dark ? "#FF8583" : "#C43D4B",
      light: dark ? "#472928" : "#FFF0F2",
      contrastText: actionContrastText,
    },
  },
  typography: {
    fontFamily:
      'Inter, "Noto Sans SC", "Microsoft YaHei UI", "Segoe UI", Arial, sans-serif',
    h1: {
      fontSize: "clamp(2.25rem, 4vw, 4rem)",
      fontWeight: 720,
      letterSpacing: "-0.035em",
      lineHeight: 1.08,
    },
    h2: {
      fontSize: "clamp(1.55rem, 2.4vw, 2.25rem)",
      fontWeight: 700,
      letterSpacing: "-0.02em",
      lineHeight: 1.2,
    },
    h3: {
      fontSize: "1.125rem",
      fontWeight: 680,
      lineHeight: 1.35,
    },
    button: {
      fontWeight: 650,
      textTransform: "none",
    },
    body1: {
      lineHeight: 1.65,
    },
    body2: {
      lineHeight: 1.55,
    },
  },
  shape: {
    borderRadius: 8,
  },
  components: {
    MuiCssBaseline: {
      styleOverrides: {
        "::selection": {
          backgroundColor: alpha(dark ? "#FFFFFF" : "#17191B", 0.18),
        },
        body: {
          minWidth: 320,
        },
      },
    },
    MuiButton: {
      defaultProps: {
        disableElevation: true,
      },
      styleOverrides: {
        root: {
          minHeight: 40,
          borderRadius: 8,
          paddingInline: 18,
        },
        // The bar and the tools beside the figure.
        sizeSmall: { minHeight: 34, paddingInline: 14 },
      },
    },
    MuiPaper: {
      defaultProps: {
        elevation: 0,
      },
      styleOverrides: {
        root: {
          backgroundImage: "none",
        },
      },
    },
    MuiChip: {
      styleOverrides: {
        root: {
          fontWeight: 650,
        },
      },
    },
    MuiAlert: {
      styleOverrides: {
        root: {
          borderRadius: 10,
        },
      },
    },
    MuiTooltip: {
      defaultProps: {
        arrow: true,
      },
    },
  },
  });
}

export const theme = createLabvizTheme("light");
