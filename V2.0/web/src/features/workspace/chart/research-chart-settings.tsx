"use client";

import { useEffect, useRef, type KeyboardEvent, type ReactNode } from "react";
import { keyframes } from "@emotion/react";
import { Alert, Box, Button, ButtonBase, Checkbox, Collapse, FormControlLabel, Stack, TextField, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";
import ArrowBackRoundedIcon from "@mui/icons-material/ArrowBackRounded";
import ChevronRightRoundedIcon from "@mui/icons-material/ChevronRightRounded";
import { useTranslations } from "next-intl";

import { InfoTip } from "@/components/common/info-tip";
import { LabelMarkup, labelText } from "@/components/common/label-markup";
import { barHeights, cellShows, type BarHeight, type CellShow, type MarksShown, type ScientificChartSpec } from "@/domain/research-charts";
import { focusRing, moves, spring, still } from "@/components/common/styles";
import { ChartDetails } from "./chart-details";
import { ChartPartSettings, SummaryUnit, testProps, type ChartSettingsProps } from "./chart-part-settings";
import { partKey, samePart, type ChartPart } from "./chart-parts";
import { ChartPeaks, PeakOptions } from "./chart-peaks";
import { OrderList } from "./order-list";
import { ChartTestChoice, ChartTestNeeds, ChartTestTip } from "./research-chart-test";

type Props = ChartSettingsProps & {
  /** The part that is open; without one the settings of the whole figure are shown. */
  part: ChartPart | null; onPart: (part: ChartPart | null) => void;
  hovered: ChartPart | null; onHover: (part: ChartPart | null) => void;
  /** Two columns of the same length may be pairs, which only the user can say. */
  onPairRows?: () => void;
  /** What the open part says in numbers. */
  numbers?: ReactNode;
  /** Nothing can be set for the moment; an open part can still be left. */
  disabled: boolean;
};

const fields = { border: 0, p: 0, m: 0, minWidth: 0 };

const enter = (from: string) => ({ animation: `${keyframes({ from: { opacity: 0, transform: `translateX(${from})` } })} 220ms ${spring}`, ...still });
// As wide as its words ask for: three equal ones break the longest over two lines.
const toggle = { textTransform: "none", px: 0.5, minHeight: 36, flex: "1 1 auto", width: "auto", whiteSpace: "nowrap" };
const forwards = enter("14px"), backwards = enter("-14px");
/** Where the column stands below the figure, an open part lies over the foot of the window, so that what it changes stays in view. */
const sheet = { "@media (max-width:1199.95px)": { position: "fixed", zIndex: "appBar", right: 8, bottom: 8, width: "min(420px, calc(100vw - 16px))", maxHeight: "50vh", overflowY: "auto",
  p: 2, bgcolor: "background.paper", border: 1, borderColor: "divider", borderRadius: 2, boxShadow: 8 } };

/** The settings of the chart: of the whole figure, or of the part of it that is open. */
export function ResearchChartSettings({ part: asked, onPart, hovered, onHover, numbers, disabled, ...props }: Props) {
  const t = useTranslations("chartSettings");
  const { choices, data, peaks } = props;
  const section = useRef<HTMLDivElement>(null);
  /** What had the focus in the figure when a part was opened there, to go back to; a row of the list is found again by its part. */
  const opener = useRef<HTMLElement | null>(null);
  const exists = (part: ChartPart) => {
    switch (part.kind) {
      case "xAxis": return choices.takes("pairTimes") || (choices.takes("conditions") && data.groups.length > 0);
      case "summary": return choices.takes("summary");
      case "curve": return choices.takes("fit");
      case "peak": return !!peaks?.some(({ name }) => name === part.name);
      case "test": return choices.chosenTest !== null;
      case "group": return data.groups.includes(part.name);
      case "level": return choices.coloursLevels && data.levels.includes(part.name);
      default: return true;
    }
  };
  const part = asked && exists(asked) ? asked : null;
  const key = part && partKey(part);

  const back = useRef(false);
  const last = useRef(key);
  useEffect(() => {
    const before = last.current;
    last.current = key;
    if (before === key) return;
    if (key) {
      const focused = document.activeElement as HTMLElement | null;
      opener.current = focused === document.body || section.current?.contains(focused) ? null : focused;
      // A name can be typed at once; anything else begins at the heading.
      const field = part!.kind === "title" || part!.kind === "yAxis" ? section.current?.querySelector<HTMLElement>("input[type=text]") : null;
      (field ?? section.current?.querySelector<HTMLElement>("h3"))?.focus();
    } else if (back.current) {
      const row = section.current?.querySelector<HTMLElement>(`[data-part="${CSS.escape(before!)}"]`);
      (opener.current?.isConnected ? opener.current : row)?.focus();
    }
    back.current = false;
  }, [key, part]);

  const close = () => { back.current = true; onPart(null); };
  return <Box ref={section} onKeyDown={(event: KeyboardEvent) => { if (event.key === "Escape" && part && !event.defaultPrevented) close(); }}>
    {part ? <Stack key={key} spacing={2} data-testid="chart-part" sx={{ ...forwards, ...sheet }}>
      <Button size="small" startIcon={<ArrowBackRoundedIcon />} onClick={close} sx={{ alignSelf: "flex-start", ml: -1 }}>{t("back")}</Button>
      <Typography component="h3" variant="subtitle1" tabIndex={-1} sx={{ fontWeight: 600, outline: 0, overflowWrap: "anywhere" }}>
        {part.kind === "peak" ? t("partNamed.peak", { name: part.name }) : "name" in part ? <LabelMarkup label={part.name} /> : t(`part.${part.kind}`)}</Typography>
      <Stack component="fieldset" disabled={disabled} spacing={2} sx={fields}>
        {numbers}
        <ChartPartSettings part={part} {...props} />
      </Stack>
    </Stack> : <Box component="fieldset" disabled={disabled} sx={{ ...fields, ...backwards }}><Overview {...props} exists={exists} onPart={onPart} hovered={hovered} onHover={onHover} /></Box>}
  </Box>;
}

function Overview({ exists, onPart, hovered, onHover, ...props }: Omit<Props, "part" | "numbers" | "disabled"> & { exists: (part: ChartPart) => boolean }) {
  const { editor: { settings, change }, choices, data, language, drawn, marksFit, barWidth, curveStep, rows } = props;
  const t = useTranslations("chartSettings"), types = useTranslations("chartTypes");
  const xyText = useTranslations("researchChart");
  const { kind } = settings;
  const { layer, chosenSummary } = choices;
  const lit = (part: ChartPart) => samePart(hovered, part);
  /** The name of a part that opens its settings, as a heading or a row, and shows where it is in the figure. */
  const opens = (part: ChartPart & { kind: "title" | "yAxis" | "xAxis" | "summary" | "curve" | "test" }, heading = false, value?: ReactNode) => <ButtonBase disableRipple data-part={partKey(part)}
    onClick={() => onPart(part)} onPointerEnter={() => onHover(part)} onPointerLeave={() => onHover(null)} onFocus={(event) => { if (event.target.matches(":focus-visible")) onHover(part); }} onBlur={() => onHover(null)}
    sx={{ width: 1, minHeight: 36, px: 0.75, gap: 1, justifyContent: "flex-start", textAlign: "left", borderRadius: 1, bgcolor: lit(part) ? "action.hover" : "transparent", transition: "background-color 150ms",
      "& svg": { color: "text.secondary", transition: moves, ...still }, "&:hover svg": { transform: "translateX(2px)" }, "&:focus-visible": focusRing }}>
    <Typography component="span" variant="body2" noWrap sx={{ flex: "none", ...(heading && { fontWeight: 600 }) }}>{t(`part.${part.kind}`)}</Typography>
    <Typography component="span" variant="body2" color="text.secondary" noWrap sx={{ flex: 1, minWidth: 0, textAlign: "right" }}>{value}</Typography>
    <ChevronRightRoundedIcon fontSize="small" />
  </ButtonBase>;
  const heading = (text: string) => <Typography component="h3" variant="body2" sx={{ fontWeight: 600, px: 0.75, minHeight: 36, display: "flex", alignItems: "center" }}>{text}</Typography>;
  // The choice of the server is shown where the settings leave it to it, once that has drawn the kind.
  const summary = chosenSummary ?? (drawn?.kind === kind ? drawn.summary : null);
  const bars = summary === "mean" || summary === "median" ? "none" : summary;
  const colourOf = (name: string) => (settings.styles.find(({ group }) => group === name) ?? (drawn?.kind === kind ? drawn : undefined)?.categoryStyles?.find(({ group }) => group === name))?.color;
  const list = (of: "group" | "level", names: string[], label: string, coloured: boolean, order: (names: string[]) => void) => <OrderList label={label}
    items={names.map((name) => ({ name, color: coloured ? colourOf(name) : undefined, note: of === "group" && names.length > 1 && (layer.tests || settings.normalise) && name === choices.control ? t("control") : undefined }))}
    selected={hovered?.kind === of ? hovered.name : undefined} onOrder={order} onOpen={(name) => onPart({ kind: of, name })} onHover={(name) => onHover(name === null ? null : { kind: of, name })} />;
  // Marks that found no room are drawn as those that did.
  const wide = ["all", "control", "none"] as const;
  const shownMarks = wide[Math.max(wide.indexOf(choices.marks?.show ?? "none"), wide.indexOf(marksFit))], markLabel = choices.marks?.label ?? "p";
  const testsClosed = !!choices.fit?.compareEc50;
  return <Stack spacing={1.5}>
    {choices.emptyXY && <Alert severity="info">{xyText("emptyXY")}</Alert>}
    {choices.takes("orientation") && <ToggleButtonGroup exclusive fullWidth size="small" aria-label={t("orientation.title")} value={settings.orientation ?? "vertical"}
      onChange={(_, next: "vertical" | "horizontal" | null) => { if (next) change({ orientation: next === "vertical" ? null : next }, true); }}>
      {(["vertical", "horizontal"] as const).map((key) => <ToggleButton key={key} value={key} sx={toggle}>{t(`orientation.${key}`)}</ToggleButton>)}
    </ToggleButtonGroup>}
    {choices.takes("bins") && <Box>
      {heading(t("bins.title"))}
      <Stack spacing={1.5} sx={{ pt: 0.5 }}>
        <ToggleButtonGroup exclusive fullWidth size="small" aria-label={t("bins.height")} value={settings.barHeight}
          onChange={(_, barHeight: BarHeight | null) => { if (barHeight) change({ barHeight }, true); }}>
          {barHeights.map((key) => <ToggleButton key={key} value={key} sx={toggle}>{t(`bins.${key}`)}</ToggleButton>)}
        </ToggleButtonGroup>
        <TextField size="small" fullWidth label={t("bins.width")} type="number" value={settings.barWidth} error={choices.badBarWidth}
          helperText={choices.badBarWidth ? t("positive") : undefined} onChange={(event) => change({ barWidth: event.target.value })}
          placeholder={barWidth === undefined ? t("automatic") : t("bins.automatic", { width: String(barWidth) })}
          slotProps={{ htmlInput: { min: 0, step: "any" }, inputLabel: { shrink: true } }} />
      </Stack>
    </Box>}
    {choices.takes("offset") && <Box>
      {heading(t("offset.title"))}
      <TextField size="small" fullWidth sx={{ mt: 0.5 }} label={t("offset.step")} type="number" value={settings.curveStep} error={choices.badCurveStep}
        helperText={choices.badCurveStep ? t("notNegative") : undefined} onChange={(event) => change({ curveStep: event.target.value })}
        placeholder={curveStep === undefined ? t("automatic") : t("bins.automatic", { width: String(curveStep) })}
        slotProps={{ htmlInput: { min: 0, step: "any" }, inputLabel: { shrink: true } }} />
      <FormControlLabel label={t("offset.peaks")} sx={{ m: 0, mt: 1 }} slotProps={{ typography: { variant: "body2" } }}
        control={<Checkbox size="small" sx={{ p: 0.5, mr: 0.5 }} checked={settings.curvePeaks} onChange={(_, curvePeaks) => change({ curvePeaks }, true)} />} />
      <Collapse in={settings.curvePeaks} timeout={200} unmountOnExit sx={{ "@media (prefers-reduced-motion: reduce)": { transition: "none !important" } }}>
        <Stack spacing={1.5} sx={{ pt: 0.5 }}><PeakOptions editor={props.editor} span={props.span} straight={props.straight} onPeek={props.onPeek} /></Stack>
      </Collapse>
    </Box>}
    {choices.takes("heat") && <Box>
      {heading(t("cells.title"))}
      <Stack spacing={1.5} sx={{ pt: 0.5 }}>
        <ToggleButtonGroup exclusive fullWidth size="small" aria-label={t("cells.title")} value={choices.cells}
          onChange={(_, cells: CellShow | null) => { if (cells) change({ cells }, true); }}>
          {cellShows.map((key) => <ToggleButton key={key} value={key} sx={toggle}>{t(`cells.${key}`)}</ToggleButton>)}
        </ToggleButtonGroup>
        <SummaryUnit {...props.editor} />
      </Stack>
    </Box>}
    {choices.takes("peakFit") && <ChartPeaks {...props} hovered={hovered} onHover={onHover} onPart={onPart} />}
    {layer.tests && !data.mapping?.errorKind && <Box data-testid="chart-test">
      <Stack direction="row" sx={{ alignItems: "center" }}>
        {choices.chosenTest ? opens({ kind: "test" }, true) : heading(t("part.test"))}
        <ChartTestTip value={choices.chosenTest} language={language} disabled={testsClosed} />
      </Stack>
      <ChartTestChoice {...testProps(props)} disabled={testsClosed} />
      {props.onPairRows && <Button size="small" disabled={testsClosed} onClick={props.onPairRows} sx={{ alignSelf: "flex-start", ml: -0.75 }}>{types("pairRows")}</Button>}
      <Box sx={{ "&:not(:empty)": { pt: 1.5 } }}><ChartTestNeeds {...testProps(props)} /></Box>
    </Box>}
    {choices.markable && <Box>
      <Stack direction="row" sx={{ alignItems: "center" }}>
        {heading(t("marks.title"))}
        {marksFit !== "all" && <InfoTip label={t("marks.title")}>{t("marks.tooMany")}</InfoTip>}
      </Stack>
      <Stack spacing={1}>
        <ToggleButtonGroup exclusive fullWidth size="small" aria-label={t("marks.title")} value={shownMarks}
          onChange={(_, show: MarksShown | null) => { if (show) change({ marks: { show, label: markLabel } }, true); }}>
          {(choices.markable === "one" ? ["all", "none"] as const : wide).map((key) => <ToggleButton key={key} value={key} disabled={wide.indexOf(key) < wide.indexOf(marksFit)} sx={toggle}>
            {t(key === "all" && choices.markable === "one" ? "marks.shown" : `marks.${key}`)}</ToggleButton>)}
        </ToggleButtonGroup>
        <ToggleButtonGroup exclusive fullWidth size="small" aria-label={t("marks.label")} value={markLabel} disabled={shownMarks === "none"}
          onChange={(_, label: "p" | "stars" | null) => { if (label) change({ marks: { show: choices.marks!.show, label } }, true); }}>
          {(["p", "stars"] as const).map((key) => <ToggleButton key={key} value={key} sx={toggle}>{t(`marks.${key}`)}</ToggleButton>)}
        </ToggleButtonGroup>
      </Stack>
    </Box>}
    {choices.takes("summary") && <Box>
      {opens({ kind: "summary" }, true)}
      <ToggleButtonGroup exclusive fullWidth size="small" aria-label={t("part.summary")} value={bars}
        // Without its bars a mean stays marked, in a chart that marks one of itself.
        onChange={(_, next: ScientificChartSpec["summary"] | null) => { if (next) change({ summary: next === "none" && layer.defaultSummary !== "none" ? "mean" : next }, true); }}>
        {(["none", "mean_sd", "mean_sem", "mean_ci95"] as const).map((key) => <ToggleButton key={key} value={key} disabled={key !== "none" && !choices.availableSummaries.includes(key)} sx={toggle}>{t(`errorBars.${key}`)}</ToggleButton>)}
      </ToggleButtonGroup>
    </Box>}
    {choices.takes("joinMeans") && <FormControlLabel label={t("joinMeans")} sx={{ m: 0 }} slotProps={{ typography: { variant: "body2" } }}
      control={<Checkbox size="small" sx={{ p: 0.5, mr: 0.5 }} checked={choices.chosenSummary !== "none" && choices.joinsMeans}
        // The line runs through the means: with one value per x, through the points.
        onChange={(_, joinMeans) => change(joinMeans ? { joinMeans, ...(choices.chosenSummary === "none" && { summary: "mean" }) }
          : choices.chosenSummary === "mean" && settings.points !== false ? { summary: "none" } : { joinMeans }, true)} />} />}
    {choices.takes("showPoints") && <FormControlLabel label={t("showPoints")} sx={{ m: 0 }} slotProps={{ typography: { variant: "body2" } }}
      control={<Checkbox size="small" sx={{ p: 0.5, mr: 0.5 }} checked={settings.points ?? (drawn?.kind === kind ? drawn.showPoints : true)} onChange={(_, points) => change({ points }, true)} />} />}
    {/* The two readings of a pair are no groups to order; the axis says which comes first. */}
    {!choices.takes("peakFit") && data.groups.length > 0 && !(choices.takes("pairTimes") && !data.mapping?.group) && <Box>
      {heading(t("groupsHeading"))}
      {list("group", choices.listedGroups, t("groups"), !choices.coloursLevels && !choices.takes("heat"), (groupOrder) => change({ groupOrder }, true))}
    </Box>}
    {/* A correlation runs over the rows and draws none. */}
    {(choices.ordersLevels || choices.coloursLevels) && !(choices.takes("heat") && choices.cells !== "mean") && data.levels.length > 0 && <Box>
      {heading(data.mapping!.factorB!)}
      {list("level", choices.takes("heat") ? rows ?? choices.listedLevels : choices.listedLevels, t("levels", { factor: data.mapping!.factorB! }), choices.coloursLevels, (levelOrder) => change({ levelOrder }, true))}
    </Box>}
    <Box>
      {opens({ kind: "title" }, false, labelText(settings.title))}
      {opens({ kind: "yAxis" }, false, labelText(settings.valueTitle ?? ""))}
      {exists({ kind: "xAxis" }) && opens({ kind: "xAxis" })}
      {exists({ kind: "curve" }) && opens({ kind: "curve" }, false, settings.fitModel && xyText(`models.${settings.fitModel}`))}
      <ChartDetails editor={props.editor} choices={choices} language={language} legend={props.legend} />
    </Box>
  </Stack>;
}
