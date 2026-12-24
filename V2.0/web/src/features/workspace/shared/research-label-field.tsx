"use client";

import { InputAdornment, TextField, type TextFieldProps } from "@mui/material";
import { useTranslations } from "next-intl";

import { InfoTip } from "@/components/common/info-tip";

/** A field for a text on a chart or a figure, with the formatting it takes. */
export function ResearchLabelField({ label, ...field }: Pick<TextFieldProps, "size" | "value" | "onChange" | "disabled" | "error"> & {
  label: string; "data-figure-field"?: string;
}) {
  const t = useTranslations("researchLabels");
  return <TextField {...field} label={label} slotProps={{
    htmlInput: { maxLength: 160 },
    input: { endAdornment: <InputAdornment position="end">
      <InfoTip label={t("formattingHelp", { field: label })}>
        {t("formattingExamples", { subscript: "H_{2}O", superscript: "mm^{2}", italics: "*E. coli*" })}
      </InfoTip>
    </InputAdornment> },
  }} />;
}
