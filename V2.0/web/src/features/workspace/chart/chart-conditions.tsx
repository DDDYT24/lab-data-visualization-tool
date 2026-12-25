import { Box, Button, ButtonBase, Checkbox, FormControlLabel, IconButton, TextField, Typography } from "@mui/material";
import CloseIcon from "@mui/icons-material/CloseRounded";
import { InfoTip } from "@/components/common/info-tip";
import { LabelMarkup } from "@/components/common/label-markup";
import type { Condition, ConditionTable } from "@/domain/research-charts";

const MOST_ROWS = 8;

/** The "+ / −" rows drawn under the axis in place of the group names. */
export function ChartConditions({ table, groups, language, closed, onChange }: {
  /** `table.groups`: those filled in. A group that new data bring is not, until one of its cells is clicked. */
  table: ConditionTable; groups: string[]; language: "en" | "zh";
  /** Why no table can be started; one that is there can still be removed. */
  closed: string | null;
  /** `picked`: a click, not typing. */
  onChange: (table: ConditionTable, picked: boolean) => void;
}) {
  const t = (en: string, cn: string) => language === "zh" ? cn : en;
  const { rows } = table;
  const add = () => onChange({ groups: rows.length ? table.groups : groups, rows: [...rows, { label: "", groups: [] }] }, true);
  const replace = (index: number, row: Condition, picked: boolean, filled = table.groups) =>
    onChange({ groups: filled, rows: rows.map((old, i) => i === index ? row : old) }, picked);
  const name = t("+ / − table under the axis", "轴下 + / − 条件表"), shut = closed !== null && !rows.length;
  return <Box>
    <FormControlLabel disabled={shut} control={<Checkbox checked={rows.length > 0} onChange={(_, checked) => checked ? add() : onChange({ groups: [], rows: [] }, true)} />}
      label={name} />
    {shut && <InfoTip label={name}>{closed}</InfoTip>}
    {rows.length > 0 && <Box sx={{ overflowX: "auto" }}>
      <Box role="table" aria-label={t("Conditions", "条件表")} sx={{
        display: "grid", alignItems: "center", columnGap: 0.5, rowGap: 1.5, pt: 1, minWidth: "min-content",
        gridTemplateColumns: `minmax(112px, 1fr) repeat(${groups.length}, minmax(44px, 104px)) 36px`,
      }}>
        <Box role="row" sx={{ display: "contents" }}>
          <Box role="columnheader" aria-label={t("Condition", "条件")} />
          {groups.map((group) => <Typography key={group} role="columnheader" variant="caption" title={group} noWrap
            sx={{ textAlign: "center" }}><LabelMarkup label={group} /></Typography>)}
          <Box role="columnheader" aria-label={t("Remove", "删除")} />
        </Box>
        {rows.map((row, index) => {
          const name = row.label.trim() || t(`Condition ${index + 1}`, `条件 ${index + 1}`);
          return <Box role="row" key={index} sx={{ display: "contents" }}>
            <Box role="cell"><TextField size="small" fullWidth value={row.label} error={!row.label.trim()}
              label={t(`Condition ${index + 1}`, `条件 ${index + 1}`)} slotProps={{ htmlInput: { maxLength: 80 } }}
              onChange={(event) => replace(index, { ...row, label: event.target.value }, false)} /></Box>
            {groups.map((group) => {
              const filled = table.groups.includes(group);
              const on = filled && row.groups.includes(group);
              return <Box role="cell" key={group}><ButtonBase aria-pressed={on}
                aria-label={`${name} · ${group}${filled ? "" : t(" · not filled in", " · 未填写")}`}
                onClick={() => replace(index, { ...row, groups: on ? row.groups.filter((item) => item !== group) : [...row.groups, group] }, true,
                  filled ? table.groups : [...table.groups, group])}
                sx={{
                  width: 1, height: 40, borderRadius: 1, border: 1, borderStyle: filled ? "solid" : "dashed", borderColor: on ? "primary.main" : "divider", fontSize: 18,
                  color: on ? "primary.contrastText" : "text.secondary", bgcolor: on ? "primary.main" : "transparent",
                  transition: "background-color 150ms, border-color 150ms, color 150ms, transform 150ms",
                  "&:hover, &.Mui-focusVisible": { borderColor: "primary.main", transform: "scale(1.04)" },
                  "@media (prefers-reduced-motion: reduce)": { transition: "none", "&:hover, &.Mui-focusVisible": { transform: "none" } },
                }}>{filled ? on ? "+" : "−" : ""}</ButtonBase></Box>;
            })}
            <Box role="cell"><IconButton size="small" aria-label={t(`Remove ${name}`, `删除 ${name}`)}
              onClick={() => onChange({ ...table, rows: rows.filter((_, i) => i !== index) }, true)}><CloseIcon fontSize="small" /></IconButton></Box>
          </Box>;
        })}
      </Box>
    </Box>}
    {rows.length > 0 && <Button size="small" sx={{ mt: 1 }} disabled={rows.length >= MOST_ROWS} onClick={add}>
      {t("Add condition", "添加条件")}</Button>}
  </Box>;
}
