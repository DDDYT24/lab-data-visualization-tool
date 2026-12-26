import type { Metadata } from "next";
import { cookies, headers } from "next/headers";
import type { ReactNode } from "react";

import enMessages from "@/messages/en.json";
import zhMessages from "@/messages/zh.json";

import "./globals.css";
import { resolveLocale } from "./locale";
import { AppProviders } from "./providers";

export const metadata: Metadata = {
  title: {
    default: "LabViz — Experiment data to publication figures",
    template: "%s · LabViz",
  },
  description:
    "A guided scientific data visualization workflow for experimenters who do not use Python.",
};

export default async function RootLayout({ children }: { children: ReactNode }) {
  const cookieStore = await cookies();
  const locale = resolveLocale(cookieStore.get("labviz-locale")?.value, (await headers()).get("accept-language"));
  const messages = locale === "zh" ? zhMessages : enMessages;

  return (
    <html lang={locale}>
      <body>
        <AppProviders locale={locale} messages={messages} localRuntime={process.env.LABVIZ_DESKTOP_MODE === '1'}>
          {children}
        </AppProviders>
      </body>
    </html>
  );
}
