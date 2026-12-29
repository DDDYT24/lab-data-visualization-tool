import { z } from "zod";
import { request } from "./labviz-api";

const path = (id: string) => `/projects/${encodeURIComponent(id)}/research`;
const json = (value: unknown) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) });
/** A template as the list shows it: the columns of each of its tables and the panels they fill. */
const templateRecord = z.object({ id: z.string(), name: z.string(), createdAt: z.string(), hasResults: z.boolean(), oneFile: z.boolean(),
  sources: z.array(z.object({ columns: z.array(z.string()), panels: z.array(z.string()) })) });
const refusal = z.object({ code: z.string(), params: z.record(z.string(), z.union([z.string(), z.number()])) }).nullable();
const sideSchema = z.object({ value: z.number(), lower: z.number().nullable(), upper: z.number().nullable() });
const headerSchema = z.object({ method: z.string().nullable(), methodVersion: z.string().nullable(), unit: z.string().nullable() });
export const differenceSchema = z.object({
  before: headerSchema, after: headerSchema, methodChanged: z.boolean(), versionChanged: z.boolean(), unitChanged: z.boolean(), total: z.number(),
  rows: z.array(z.object({
    kind: z.enum(["n", "summary", "statistic", "estimate", "p", "fit"]), name: z.string(), group: z.string().nullable(), other: z.string().nullable(),
    level: z.union([z.string(), z.number()]).nullable(), before: sideSchema.nullable(), after: sideSchema.nullable(), change: z.number().nullable(),
  })),
});
const report = z.object({ panel: z.string(), title: z.string(), status: z.enum(["ready", "blocked"]), observations: z.number(), message: z.string(), refusal, difference: differenceSchema.nullable() });
const replacementSchema = z.object({ token: z.string(), expectedRevision: z.string().nullable(), panels: z.array(report), readyCount: z.number(), figureReady: z.boolean(), figureError: z.string().nullable(), figureRefusal: refusal, imageBefore: z.string().nullable(), imageAfter: z.string().nullable() });
export const notesSchema = z.object({ legendEn: z.string(), legendZh: z.string(), methodsEn: z.string(), methodsZh: z.string() });
const manifestSchema = z.looseObject({ boardId: z.string(), originalUploadsIncluded: z.boolean(), identifiersIncluded: z.array(z.string()), panels: z.array(z.looseObject({ label: z.string(), revisionId: z.string(), dataRole: z.string(), sourceCsvRows: z.number() })) });
const outputPreviewSchema = z.object({ token: z.string(), manifest: manifestSchema, notes: notesSchema, files: z.array(z.object({ name: z.string(), bytes: z.number().nullable(), sha256: z.string().nullable() })) });
const outputSchema = z.object({ id: z.string(), kind: z.enum(["research", "reproduction"]), boardId: z.string(), sha256: z.string(), createdAt: z.string() });
export type TemplateRecord = z.infer<typeof templateRecord>;
export type ReplacementPreview = z.infer<typeof replacementSchema>;
export type ResultDifference = z.infer<typeof differenceSchema>;
export type OutputPreview = z.infer<typeof outputPreviewSchema>;
export type OutputNotes = z.infer<typeof notesSchema>;
export type SavedOutput = z.infer<typeof outputSchema>;
export const researchReuseApi = {
  /** `later`: how many of them only a later version can read. */
  templates(id: string) { return request(path(id) + "/templates", z.object({ templates: z.array(templateRecord), later: z.number() })); },
  create(id: string, boardId: string, name: string) { return request(path(id) + "/templates", templateRecord, json({ boardId, name })); },
  /** The server reads the file: its size and its recipe are checked there. */
  import(id: string, file: File) { return request(path(id) + "/templates/import", templateRecord, { method: "POST", headers: { "Content-Type": "application/json" }, body: file }); },
  templateUrl(id: string, template: string) { return `/api/v1${path(id)}/templates/${encodeURIComponent(template)}`; },
  /** What the columns of a new file are called as one of the template's tables. */
  async columns(id: string, template: string, table: number, file: File) {
    const body = new FormData(); body.append("file", file);
    return (await request(path(id) + `/templates/${encodeURIComponent(template)}/columns?table=${table}`, z.object({ columns: z.array(z.string()) }), { method: "POST", body })).columns;
  },
  /** `tables` gives each of the template's tables one of the files and its column names. */
  preview(id: string, template: string, files: File[], tables: { file: number; fields: Record<string, string> }[], revision: string | null, labelsAreData = false) {
    const body = new FormData(); files.forEach((file) => body.append("file", file)); body.append("tables", JSON.stringify(tables));
    if (revision) body.append("expectedRevision", revision);
    if (labelsAreData) body.append("labelsAreData", "true");
    return request(path(id) + `/templates/${encodeURIComponent(template)}/preview`, replacementSchema, { method: "POST", body });
  },
  apply(id: string, token: string, expectedRevision: string | null) { return request(path(id) + "/template-apply", z.object({ boardId: z.string().nullable(), revisionId: z.string().nullable(), chartIds: z.array(z.string()) }), json({ token, expectedRevision })); },
  previewOutput(id: string, boardId: string, dpi = 600) { return request(path(id) + `/outputs/preview?dpi=${dpi}`, outputPreviewSchema, json({ boardId })); },
  freeze(id: string, token: string, notes: OutputNotes) { return request(path(id) + "/outputs", outputSchema, json({ token, notes, reviewedIncludedData: true })); },
  /** The caller has shown that the bundle holds the complete data tables. */
  saveBundle(id: string, boardId: string) { return request(path(id) + "/outputs/bundle", outputSchema.extend({ notReproducible: z.array(z.string()) }), json({ boardId, reviewedIncludedData: true })); },
  outputs(id: string) { return request(path(id) + "/outputs", z.object({ outputs: z.array(outputSchema) })); },
  download(id: string, output: string) { return `/api/v1${path(id)}/outputs/${encodeURIComponent(output)}/download`; },
};
