import { createFileRoute } from "@tanstack/react-router";
import { ApiPage } from "@/components/workspace-pages";
import { pageSeo } from "@/lib/seo";

export const Route = createFileRoute("/api")({
  head: () =>
    pageSeo("API reference | MLOpsHub", "Explore the model prediction API endpoints for MLOpsHub."),
  component: ApiPage,
});
