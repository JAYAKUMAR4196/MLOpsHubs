import { createFileRoute } from "@tanstack/react-router";
import { DatasetsPage } from "@/components/workspace-pages";
import { pageSeo } from "@/lib/seo";

export const Route = createFileRoute("/datasets")({
  head: () =>
    pageSeo("Datasets | MLOpsHub", "Review validated and versioned machine-learning datasets."),
  component: DatasetsPage,
});
