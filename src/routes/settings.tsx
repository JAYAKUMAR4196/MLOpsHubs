import { createFileRoute } from "@tanstack/react-router";
import { SettingsPage } from "@/components/workspace-pages";
import { pageSeo } from "@/lib/seo";

export const Route = createFileRoute("/settings")({
  head: () =>
    pageSeo("Settings | MLOpsHub", "Configure the MLOpsHub model service and workspace defaults."),
  component: SettingsPage,
});
