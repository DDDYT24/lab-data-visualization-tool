import { AppShell } from "@/components/layout/app-shell";
import { HomeScreen } from "@/features/home/home-screen";
import { QuickPlotScreen } from "@/features/home/quick-plot-screen";

export default async function HomePage({ searchParams }: { searchParams: Promise<{ workspace?: string | string[] }> }) {
  const quick = (await searchParams).workspace === "quick";
  return (
    <AppShell landing>
      {quick ? <QuickPlotScreen /> : <HomeScreen />}
    </AppShell>
  );
}
