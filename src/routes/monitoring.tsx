import { createFileRoute } from "@tanstack/react-router";
import { MonitoringPage } from "@/components/workspace-pages";
import { pageSeo } from "@/lib/seo";

export const Route = createFileRoute("/monitoring")({
  head: () =>
    pageSeo(
      "Monitoring | MLOpsHub",
      "Track production prediction volume, latency, errors, and data drift.",
    ),
  component: MonitoringPage,
});
