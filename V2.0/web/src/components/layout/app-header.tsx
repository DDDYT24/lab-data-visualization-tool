"use client";

import AccountCircleOutlinedIcon from "@mui/icons-material/AccountCircleOutlined";
import Brightness4RoundedIcon from "@mui/icons-material/Brightness4Rounded";
import Brightness7RoundedIcon from "@mui/icons-material/Brightness7Rounded";
import HelpOutlineRoundedIcon from "@mui/icons-material/HelpOutlineRounded";
import HistoryRoundedIcon from "@mui/icons-material/HistoryRounded";
import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";
import LoginRoundedIcon from "@mui/icons-material/LoginRounded";
import LogoutRoundedIcon from "@mui/icons-material/LogoutRounded";
import MenuRoundedIcon from "@mui/icons-material/MenuRounded";
import SettingsOutlinedIcon from "@mui/icons-material/SettingsOutlined";
import TranslateRoundedIcon from "@mui/icons-material/TranslateRounded";
import { Badge, Box, Button, Divider, IconButton, ListItemIcon, Menu, MenuItem, Tooltip } from "@mui/material";
import { useTheme } from "@mui/material/styles";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslations } from "next-intl";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState, type ReactNode } from "react";

import { focusRing, moves, still } from "@/components/common/styles";
import { LabVizApiError, labvizApi } from "@/lib/api/labviz-api";
import { forgetUnsaved } from "@/lib/handoff";
import { useUpdates } from "@/lib/updates";
import { loadUserPreferences, saveUserPreferences } from "@/lib/user-preferences";

import { EmailCodeDialog } from "./email-code-dialog";
import { LabvizLogo } from "./labviz-logo";
import { languages, LanguageSwitcher, useChangeLanguage } from "./language-switcher";

/** The height of the bar where it is one row. */
export const BAR_HEIGHT = 52;

const pages = [
  { href: "/", label: "home" }, { href: "/history", label: "navProjects" }, { href: "/help", label: "help" }, { href: "/about", label: "navAbout" },
] as const;

/**
 * The one bar at the top of every screen. A screen with controls of its own puts them in the
 * place of the page links; language and theme are in the menu then.
 */
export function AppHeader({ children, menu }: {
  children?: ReactNode;
  /** Items of the screen itself, before those of the app. */
  menu?: { label: string; onClick: () => void }[];
}) {
  const t = useTranslations("app");
  const pathname = usePathname();
  const dark = useTheme().palette.mode === "dark";
  const queryClient = useQueryClient();
  const [signInOpen, setSignInOpen] = useState(false);
  const [menuAnchor, setMenuAnchor] = useState<HTMLElement | null>(null);
  const language = useChangeLanguage();
  const authQuery = useQuery({
    queryKey: ["auth-state"],
    // This small public request is intentionally allowed to finish across route
    // changes. WebKit reports a cancelled same-origin fetch as a page error,
    // while React Query still ignores a stale result after navigation.
    queryFn: () => labvizApi.getAuthState(),
  });
  const close = () => setMenuAnchor(null);
  const logoutMutation = useMutation({
    mutationFn: () => labvizApi.logout(),
    onSuccess: (state) => {
      forgetUnsaved();
      queryClient.setQueryData(["auth-state"], state);
      void queryClient.invalidateQueries({ queryKey: ["projects"] });
      close();
    },
  });
  const user = authQuery.data?.authenticated ? authQuery.data.user : null;
  const localUser = user?.id === "local-profile" || (
    authQuery.error instanceof LabVizApiError &&
    authQuery.error.code === "local-session-required"
  );
  const themeLabel = t(dark ? "switchToLightTheme" : "switchToDarkTheme");
  const themeIcon = dark ? <Brightness7RoundedIcon fontSize="small" /> : <Brightness4RoundedIcon fontSize="small" />;
  const toggleTheme = () => saveUserPreferences({ ...loadUserPreferences(), appearance: dark ? "light" : "dark" });
  const own = children !== undefined;
  const { status: updates } = useUpdates();
  const newer = updates?.automatic && updates.result?.outcome === "newer" ? updates.result.version : null;
  const accountLabel = user?.email ?? t("signIn");

  return <>
    <Box component="header" sx={{
      bgcolor: "background.default",
      display: "flex", alignItems: "center", flexWrap: "wrap", columnGap: 1, rowGap: 0.5, minHeight: BAR_HEIGHT, px: { xs: 1.5, sm: 2 }, py: 0.5,
      "& .MuiButton-root:hover": { transform: "scale(1.03)" }, "& .MuiButton-root:active": { transform: "scale(.97)" },
      "& .MuiIconButton-root:hover": { transform: "scale(1.1)" }, "& .MuiIconButton-root:active": { transform: "scale(.94)" },
      "& .MuiButton-root, & .MuiIconButton-root": { transition: moves, ...still },
      // In one row it stays in reach over a screen that scrolls, as the undo and the save are here; in more it would cover too much of the work.
      "@media (min-width:1200px)": { flexWrap: "nowrap", ...(own && { position: "sticky", top: 0, zIndex: 10 }) },
    }}>
      <Box component={Link} href="/" prefetch={false} sx={{ display: "flex", flex: "none", borderRadius: "8px", px: 0.75, py: 0.5, transition: moves, "&:hover": { bgcolor: "action.hover" }, "&:focus-visible": focusRing, ...still }}>
        {/* Beside the controls of a screen a phone has room for the flask alone. */}
        <Box sx={{ display: "flex", overflow: "hidden", "& svg": { flex: "none" }, ...(own && { width: { xs: 26, sm: "auto" } }) }}><LabvizLogo /></Box>
      </Box>
      {own ? children : <>
        <Box component="nav" aria-label={t("primaryNavigation")} sx={{ display: { xs: "none", md: "flex" }, gap: 0.5, ml: 1 }}>
          {pages.map(({ href, label }) => <Button key={href} component={Link} href={href} prefetch={false} size="small"
            aria-current={pathname === href ? "page" : undefined}
            sx={{ minHeight: 34, minWidth: 0, px: 1.5, borderRadius: "8px", color: pathname === href ? "text.primary" : "text.secondary", ...(pathname === href && { bgcolor: "action.selected" }) }}>{t(label)}</Button>)}
        </Box>
        <Box sx={{ flex: 1 }} />
        <Tooltip title={themeLabel}><IconButton aria-label={themeLabel} onClick={toggleTheme} sx={{ width: 36, height: 36 }}>{themeIcon}</IconButton></Tooltip>
        <LanguageSwitcher />
        {!authQuery.isPending && !localUser && <Tooltip title={accountLabel}><IconButton aria-label={accountLabel} sx={{ width: 36, height: 36, display: { xs: "none", sm: "inline-flex" } }}
          onClick={(event) => (user ? setMenuAnchor(event.currentTarget) : setSignInOpen(true))}><AccountCircleOutlinedIcon fontSize="small" /></IconButton></Tooltip>}
      </>}
      <IconButton aria-label={newer ? `${t("menu")}, ${t("newVersion", { version: newer })}` : t("menu")} aria-haspopup="menu" aria-expanded={menuAnchor !== null} onClick={(event) => setMenuAnchor(event.currentTarget)}
        sx={{ width: 36, height: 36, flex: "none", ...(own && { order: { xs: 3, lg: 9 } }) }}><Badge color="success" variant="dot" invisible={!newer}><MenuRoundedIcon fontSize="small" /></Badge></IconButton>
    </Box>
    {!localUser ? <EmailCodeDialog onClose={() => setSignInOpen(false)} open={signInOpen} /> : null}
    <Menu anchorEl={menuAnchor} onClose={close} open={Boolean(menuAnchor)} transitionDuration={180}>
      {menu?.map(({ label, onClick }) => <MenuItem key={label} onClick={() => { close(); onClick(); }}>{label}</MenuItem>)}
      {!!menu?.length && <Divider />}
      {own && <MenuItem onClick={() => { close(); toggleTheme(); }}><ListItemIcon>{themeIcon}</ListItemIcon>{themeLabel}</MenuItem>}
      {own && languages.filter(({ locale }) => locale !== language.locale).map(({ locale, name }) => <MenuItem key={locale} lang={locale} disabled={language.changing}
        onClick={() => { close(); language.change(locale); }}><ListItemIcon><TranslateRoundedIcon fontSize="small" /></ListItemIcon>{name}</MenuItem>)}
      {own && <Divider />}
      <MenuItem component={Link} href="/history" prefetch={false} onClick={close}><ListItemIcon><HistoryRoundedIcon fontSize="small" /></ListItemIcon>{t("history")}</MenuItem>
      <MenuItem component={Link} href="/help" prefetch={false} onClick={close}><ListItemIcon><HelpOutlineRoundedIcon fontSize="small" /></ListItemIcon>{t("help")}</MenuItem>
      <MenuItem component={Link} href="/about" prefetch={false} onClick={close}><ListItemIcon><Badge color="success" variant="dot" invisible={!newer}><InfoOutlinedIcon fontSize="small" /></Badge></ListItemIcon>{newer ? t("newVersion", { version: newer }) : t("navAbout")}</MenuItem>
      <MenuItem component={Link} href="/settings" prefetch={false} onClick={close}><ListItemIcon><SettingsOutlinedIcon fontSize="small" /></ListItemIcon>{t("settings")}</MenuItem>
      {!localUser && <Divider />}
      {localUser ? null : user ? <MenuItem disabled={logoutMutation.isPending} onClick={() => logoutMutation.mutate()}>
        <ListItemIcon><LogoutRoundedIcon fontSize="small" /></ListItemIcon>{t("signOut")}</MenuItem>
        : <MenuItem onClick={() => { close(); setSignInOpen(true); }}><ListItemIcon><LoginRoundedIcon fontSize="small" /></ListItemIcon>{t("signIn")}</MenuItem>}
    </Menu>
  </>;
}
