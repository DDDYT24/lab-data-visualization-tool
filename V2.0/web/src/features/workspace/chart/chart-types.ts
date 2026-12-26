import { layerKinds, layers, type LayerKind } from "@/domain/capabilities";
import type { TableType } from "@/domain/research-preparation";

/** The tables that have one chart of their own, which is no kind of the registry. */
const ownCharts = ["contingency", "survival"] as const;
type OwnChart = (typeof ownCharts)[number];
export type ChartTypeKey = LayerKind | OwnChart;
export const isOwnChart = (key: string | null | undefined): key is OwnChart => ownCharts.some((own) => own === key);

/** Where the data of a chart can be given what they lack: in the fields for the columns of the files, or nowhere: a table is of its type, a saved chart keeps its data. */
export type DataPlace = "files" | "table" | "chart";
/** What a table lacks for a type: roles of its columns, another kind of table, or what the server says of its values. */
export type Lack = { roles: string[] } | { table: OwnChart | "measured" } | { refusal: unknown };
export type ChartType = { key: ChartTypeKey; lacks: Lack | null };

/** The columns a type needs and the data have none for. In files each has to be named, the measurement too. */
export const missingRoles = (kind: LayerKind, mapping: Record<string, string | null> | undefined, files = false) =>
  [...(files ? ["value"] : []), ...layers[kind].roles].filter((role) => !mapping?.[role]);

/** Every type of chart, those that fit the table first, and of these the ones that show most of its columns. */
export function chartTypes({ table, mapping, files, refused }: {
  /** Unknown for files, which hold measured values. */
  table?: TableType; mapping?: Record<string, string | null>;
  /** The data are files, whose columns are named by hand. */
  files?: boolean;
  /** What the server refused to draw of this table, by type. */
  refused?: Partial<Record<LayerKind, unknown>>;
}): ChartType[] {
  const measured = !isOwnChart(table);
  const placed = [
    ...layerKinds.map((key) => {
      const roles = missingRoles(key, mapping, files);
      const lacks: Lack | null = !measured ? { table: "measured" } : roles.length ? { roles } : refused?.[key] ? { refusal: refused[key] } : null;
      return { key, lacks, place: !lacks ? layers[key].roles.length ? 0 : 1 : "refusal" in lacks ? 2 : 3 };
    }),
    ...ownCharts.map((key) => ({ key, lacks: key === table ? null : { table: key }, place: key === table ? 0 : 4 })),
  ];
  return [0, 1, 2, 3, 4].flatMap((place) => placed.filter((type) => type.place === place).map(({ key, lacks }) => ({ key, lacks })));
}
