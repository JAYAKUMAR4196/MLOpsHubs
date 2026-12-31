import { createFileRoute } from "@tanstack/react-router";
import { DeploymentsPage } from "@/components/workspace-pages";
import { pageSeo } from "@/lib/seo";

export const Route = createFileRoute("/deployments")({
  head: () =>
    pageSeo("Deployments | MLOpsHub", "Review active model deployments and prediction endpoints."),
  component: DeploymentsPage,
});
