import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { Boxes, Rocket, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { mlopsApi, type ModelRecord } from "@/lib/mlops-api";
import {
  EmptyState,
  LoadingPanel,
  OfflineBanner,
  PageFrame,
  StatusBadge,
  TaskBadge,
  formatDateTime,
  formatMetric,
  useMlopsWorkspace,
} from "./shared";

export function ModelsPage() {
  const navigate = useNavigate();
  const { isOnline, isChecking, isDataLoading, models, deployments, retryAll } =
    useMlopsWorkspace();
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const statusMutation = useMutation({
    mutationFn: ({ id, status }: { id: string; status: "staging" | "production" | "archived" }) =>
      mlopsApi.updateModelStatus(id, status),
    onSuccess: (updated) => {
      toast.success(`${updated.model_name} v${updated.version} marked ${updated.status}`);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const deployMutation = useMutation({
    mutationFn: (modelId: string) => mlopsApi.deploy(modelId, "/predict"),
    onSuccess: (dep) => {
      toast.success(`Deployed ${dep.model_name} v${dep.model_version} to ${dep.endpoint}`);
      void navigate({ to: "/deployments" });
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const deleteMutation = useMutation({
    mutationFn: (modelId: string) => mlopsApi.deleteModel(modelId),
    onSuccess: (_res, deletedId) => {
      toast.success("Model version deleted");
      if (selectedId === deletedId) setSelectedId(null);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const activeModelIds = new Set(
    deployments.filter((d) => d.status === "active").map((d) => d.model_id),
  );
  const selectedModel: ModelRecord | undefined =
    models.find((m) => m.id === selectedId) ?? models[0];

  return (
    <PageFrame
      eyebrow="Versioned artifacts"
      title="Model registry"
      description="Inspect versioned models, evaluation metrics, feature importance, lifecycle status, and deployment state."
    >
      {!isChecking && !isOnline ? <OfflineBanner onRetry={retryAll} /> : null}

      {isDataLoading ? (
        <LoadingPanel rows={5} />
      ) : models.length === 0 ? (
        <EmptyState
          icon={Boxes}
          title="No models registered yet"
          description="Train a model from the Experiments page to register version 1 here."
        />
      ) : (
        <div className="grid gap-4 xl:grid-cols-3">
          <section className="overflow-hidden rounded-lg border border-border bg-card xl:col-span-2">
            <div className="border-b border-border px-5 py-4">
              <h3 className="text-sm font-semibold">Registered models ({models.length})</h3>
            </div>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Model</TableHead>
                    <TableHead>Task</TableHead>
                    <TableHead>Algorithm</TableHead>
                    <TableHead>Primary metric</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead>Actions</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {models.map((model) => {
                    const isDeployed = activeModelIds.has(model.id);
                    const isSelected = selectedModel?.id === model.id;
                    return (
                      <TableRow
                        key={model.id}
                        onClick={() => setSelectedId(model.id)}
                        className={`cursor-pointer ${isSelected ? "bg-accent/50" : ""}`}
                      >
                        <TableCell>
                          <p className="font-medium">{model.model_name}</p>
                          <p className="font-mono text-[10px] text-muted-foreground">
                            v{model.version} · {model.dataset_name} v{model.dataset_version}
                          </p>
                        </TableCell>
                        <TableCell>
                          <TaskBadge task={model.task} />
                        </TableCell>
                        <TableCell className="text-xs text-muted-foreground">
                          {model.algorithm}
                        </TableCell>
                        <TableCell className="font-mono text-xs">
                          {formatMetric(model.metrics, model.task)}
                        </TableCell>
                        <TableCell>
                          <div className="flex flex-wrap gap-1">
                            <StatusBadge status={model.status} />
                            {isDeployed ? <StatusBadge status="active" /> : null}
                          </div>
                        </TableCell>
                        <TableCell onClick={(e) => e.stopPropagation()}>
                          <div className="flex items-center gap-1.5">
                            <Button
                              size="sm"
                              variant="default"
                              disabled={!isOnline || deployMutation.isPending}
                              onClick={() => deployMutation.mutate(model.id)}
                            >
                              <Rocket className="mr-1 size-3" />
                              Deploy
                            </Button>
                            {model.status !== "archived" ? (
                              <Button
                                size="sm"
                                variant="outline"
                                disabled={!isOnline || statusMutation.isPending}
                                onClick={() =>
                                  statusMutation.mutate({ id: model.id, status: "archived" })
                                }
                              >
                                Archive
                              </Button>
                            ) : (
                              <Button
                                size="sm"
                                variant="outline"
                                disabled={!isOnline || statusMutation.isPending}
                                onClick={() =>
                                  statusMutation.mutate({ id: model.id, status: "staging" })
                                }
                              >
                                Restore
                              </Button>
                            )}
                            <Button
                              size="icon"
                              variant="ghost"
                              aria-label={`Delete ${model.model_name} v${model.version}`}
                              disabled={!isOnline || isDeployed || deleteMutation.isPending}
                              title={
                                isDeployed
                                  ? "Deactivate deployment before deleting"
                                  : "Delete model version"
                              }
                              className="size-8 text-muted-foreground hover:text-destructive"
                              onClick={() => {
                                if (
                                  window.confirm(
                                    `Delete model "${model.model_name}" (v${model.version}) and its experiment/log history?`,
                                  )
                                ) {
                                  deleteMutation.mutate(model.id);
                                }
                              }}
                            >
                              <Trash2 className="size-3.5" />
                            </Button>
                          </div>
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </div>
          </section>

          <section className="space-y-4 rounded-lg border border-border bg-card p-5">
            {selectedModel ? (
              <>
                <div>
                  <p className="font-mono text-[10px] uppercase text-primary">
                    Model card · v{selectedModel.version}
                  </p>
                  <h3 className="text-base font-semibold">{selectedModel.model_name}</h3>
                  <p className="text-xs text-muted-foreground">
                    {selectedModel.algorithm} · {formatDateTime(selectedModel.created_at)}
                  </p>
                </div>

                <div className="flex flex-wrap gap-2">
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={!isOnline || statusMutation.isPending}
                    onClick={() =>
                      statusMutation.mutate({ id: selectedModel.id, status: "staging" })
                    }
                  >
                    Set staging
                  </Button>
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={!isOnline || statusMutation.isPending}
                    onClick={() =>
                      statusMutation.mutate({ id: selectedModel.id, status: "production" })
                    }
                  >
                    Promote production
                  </Button>
                </div>

                <div>
                  <p className="mb-2 font-mono text-[10px] uppercase text-muted-foreground">
                    Evaluation metrics
                  </p>
                  <div className="grid grid-cols-2 gap-2">
                    {Object.entries(selectedModel.metrics).map(([key, value]) => (
                      <div
                        key={key}
                        className="rounded-md border border-border bg-background/40 p-2.5"
                      >
                        <p className="font-mono text-[10px] uppercase text-muted-foreground">
                          {key.replace(/_/g, " ")}
                        </p>
                        <p className="mt-0.5 font-mono text-sm">
                          {value !== undefined ? value.toFixed(4) : "—"}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                {selectedModel.feature_importances &&
                selectedModel.feature_importances.length > 0 ? (
                  <div>
                    <p className="mb-2 font-mono text-[10px] uppercase text-muted-foreground">
                      Feature importance
                    </p>
                    <div className="space-y-2">
                      {selectedModel.feature_importances.map((item) => (
                        <div key={item.feature} className="space-y-1">
                          <div className="flex justify-between font-mono text-[11px]">
                            <span>{item.feature}</span>
                            <span className="text-muted-foreground">
                              {(item.importance * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                            <div
                              className="h-full bg-primary"
                              style={{ width: `${Math.min(100, item.importance * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : null}

                <div>
                  <p className="mb-2 font-mono text-[10px] uppercase text-muted-foreground">
                    Input feature schema
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {selectedModel.feature_names.map((f) => (
                      <span
                        key={f}
                        className="rounded border border-border bg-background/50 px-2 py-0.5 font-mono text-[10px]"
                      >
                        {f}
                      </span>
                    ))}
                  </div>
                </div>
              </>
            ) : null}
          </section>
        </div>
      )}
    </PageFrame>
  );
}
