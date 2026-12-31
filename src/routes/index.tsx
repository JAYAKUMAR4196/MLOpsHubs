import { createFileRoute } from "@tanstack/react-router";
import { DashboardPage } from "@/components/workspace-pages";
import { pageSeo } from "@/lib/seo";

export const Route = createFileRoute("/")({
  head: () =>
    pageSeo(
      "Overview | MLOpsHub",
      "Monitor model deployments, experiments, requests, and data drift in MLOpsHub.",
    ),
  component: DashboardPage,
});
