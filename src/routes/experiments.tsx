import { createFileRoute } from "@tanstack/react-router";
import { ExperimentsPage } from "@/components/workspace-pages";
import { pageSeo } from "@/lib/seo";

export const Route = createFileRoute("/experiments")({
  head: () =>
    pageSeo(
      "Experiments | MLOpsHub",
      "Review reproducible model training runs and evaluation metrics.",
    ),
  component: ExperimentsPage,
});
