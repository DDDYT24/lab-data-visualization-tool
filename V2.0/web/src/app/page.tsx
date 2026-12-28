import { AppShell } from "@/components/layout/app-shell";
import { HomeScreen } from "@/features/home/home-screen";
import { QuickPlotScreen } from "@/features/home/quick-plot-screen";

export default async function HomePage({ searchParams }: { searchParams: Promise<{ workspace?: string | string[] }> }) {
  // The home screen does not lead here any more: new work starts in the research workspace.
  const quick = (await searchParams).workspace === "quick";
  return (
    <AppShell>
      {quick ? <QuickPlotScreen /> : <HomeScreen />}
    </AppShell>
  );
}
