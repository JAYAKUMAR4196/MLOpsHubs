import { createFileRoute } from "@tanstack/react-router";
import { ModelsPage } from "@/components/workspace-pages";
import { pageSeo } from "@/lib/seo";

export const Route = createFileRoute("/models")({
  head: () =>
    pageSeo(
      "Model registry | MLOpsHub",
      "Review model versions, evaluation metrics, and deployment state.",
    ),
  component: ModelsPage,
});
