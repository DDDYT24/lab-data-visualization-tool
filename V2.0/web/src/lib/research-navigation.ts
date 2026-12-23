export type ResearchTask = "data" | "figures" | "outputs";

/**
 * The task a link, a checkpoint or the server names. Until 2.6 charts had a task of their own,
 * "analysis", and so had "quality": both are beside the data now.
 */
export function researchTaskFromQuery(value: unknown): ResearchTask {
  return value === "figures" || value === "outputs" ? value : "data";
}
/** Whether a link or a checkpoint of 2.6 or before names the quality of the data, which the details hold now. */
export const asksForDetails = (value: unknown) => value === "quality";

export const researchHref = (projectId: string, task: ResearchTask | "analysis") =>
  `/workspace/${encodeURIComponent(projectId)}?workspace=research&researchTask=${researchTaskFromQuery(task)}`;

/** Where a listed project opens: at its last drawing, or on its quick plot. */
export const projectHref = ({ id, view }: { id: string; view?: ResearchTask | "analysis" | null }) =>
  view ? researchHref(id, view) : `/workspace/${encodeURIComponent(id)}`;

// Only navigation is remembered; data, drafts and frozen results stay in their existing stores.
export function rememberResearchNavigation(research: boolean, task?: ResearchTask) {
  const url = new URL(window.location.href);
  if (research) url.searchParams.set("workspace", "research");
  else url.searchParams.delete("workspace");
  if (task) url.searchParams.set("researchTask", task);
  window.history.replaceState(window.history.state, "", url);
}
