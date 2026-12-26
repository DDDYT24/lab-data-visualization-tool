import type { Metadata } from "next";

import { WorkspaceScreen } from "@/features/workspace/workspace-screen";

export const metadata: Metadata = {
  title: "Workspace",
};

export default async function NewWorkspacePage({ searchParams }: { searchParams: Promise<{ workspace?: string }> }) {
  const { workspace } = await searchParams;
  return (
    <WorkspaceScreen initialResearchMode={workspace === "research"} />
  );
}
