import { useEffect, useState, type FormEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { Power, Radio, Send } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { mlopsApi, type PredictionResult } from "@/lib/mlops-api";
import {
  EmptyState,
  ErrorNotice,
  LoadingPanel,
  OfflineBanner,
  PageFrame,
  StatusBadge,
  formatDateTime,
  useMlopsWorkspace,
} from "./shared";

export function DeploymentsPage() {
  const { isOnline, isChecking, isDataLoading, models, deployments, retryAll } =
    useMlopsWorkspace();
  const [selectedModelId, setSelectedModelId] = useState("");
  const [featureValues, setFeatureValues] = useState<Record<string, string>>({});
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [testError, setTestError] = useState<string | null>(null);

  const activeDeployment = deployments.find((d) => d.status === "active") ?? deployments[0];
  const targetModel =
    models.find((m) => m.id === selectedModelId) ??
    models.find((m) => m.id === activeDeployment?.model_id) ??
    models[0];

  useEffect(() => {
    if (!targetModel) return;
    setSelectedModelId((prev) => prev || targetModel.id);
    const defaults: Record<string, string> = {};
    for (const feat of targetModel.feature_names) {
      const stats = targetModel.baseline_stats?.[feat];
      if (stats?.dtype === "numeric" && stats.mean !== undefined) {
        defaults[feat] = String(Number(stats.mean.toFixed(2)));
      } else if (stats?.dtype === "categorical" && stats.frequencies) {
        defaults[feat] = Object.keys(stats.frequencies)[0] ?? "";
      } else {
        defaults[feat] = "1.0";
      }
    }
    setFeatureValues(defaults);
    setPrediction(null);
    setTestError(null);
  }, [targetModel]);

  const deployMutation = useMutation({
    mutationFn: (modelId: string) => mlopsApi.deploy(modelId, "/predict"),
    onSuccess: (dep) => {
      toast.success(`Endpoint /predict now serving ${dep.model_name} v${dep.model_version}`);
      setSelectedModelId(dep.model_id);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const toggleMutation = useMutation({
    mutationFn: ({ id, status }: { id: string; status: "active" | "inactive" }) =>
      mlopsApi.updateDeploymentStatus(id, status),
    onSuccess: (dep) => {
      toast.success(`Deployment ${dep.model_name} v${dep.model_version} is now ${dep.status}`);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const predictMutation = useMutation({
    mutationFn: () => {
      if (!targetModel) throw new Error("Select a model to run predictions.");
      const payload: Record<string, number | string> = {};
      for (const feat of targetModel.feature_names) {
        const raw = (featureValues[feat] ?? "").trim();
        if (raw === "") throw new Error(`Enter a value for ${feat}.`);
        const isCat = targetModel.baseline_stats?.[feat]?.dtype === "categorical";
        if (isCat) {
          payload[feat] = raw;
        } else {
          const num = Number(raw);
          if (Number.isNaN(num)) throw new Error(`${feat} must be a valid number.`);
          payload[feat] = num;
        }
      }
      return mlopsApi.predict(targetModel.id, payload);
    },
    onSuccess: (res) => {
      setPrediction(res);
      setTestError(null);
      toast.success(`Predicted: ${String(res.prediction)} (${res.latency_ms.toFixed(1)} ms)`);
    },
    onError: (err: Error) => {
      setTestError(err.message);
      toast.error(err.message);
    },
  });

  const handlePredict = (event: FormEvent) => {
    event.preventDefault();
    setTestError(null);
    if (!isOnline) {
      setTestError("Connect to the FastAPI ML service to serve live predictions.");
      return;
    }
    predictMutation.mutate();
  };

  return (
    <PageFrame
      eyebrow="Serving"
      title="Deployments"
      description="Promote registered model versions to REST endpoints and test live predictions directly."
    >
      {!isChecking && !isOnline ? <OfflineBanner onRetry={retryAll} /> : null}

      {isDataLoading ? (
        <LoadingPanel rows={4} />
      ) : (
        <div className="grid gap-4 xl:grid-cols-5">
          <div className="space-y-4 xl:col-span-3">
            <section className="rounded-lg border border-border bg-card p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold">Promote model version</h3>
              </div>
              <div className="flex flex-col gap-3 sm:flex-row">
                <Select value={selectedModelId} onValueChange={setSelectedModelId}>
                  <SelectTrigger className="flex-1">
                    <SelectValue placeholder="Choose a model version" />
                  </SelectTrigger>
                  <SelectContent>
                    {models.map((m) => (
                      <SelectItem key={m.id} value={m.id}>
                        {m.model_name} v{m.version} ({m.algorithm})
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Button
                  disabled={!isOnline || !selectedModelId || deployMutation.isPending}
                  onClick={() => deployMutation.mutate(selectedModelId)}
                >
                  {deployMutation.isPending ? "Deploying…" : "Deploy to /predict"}
                </Button>
              </div>
            </section>

            {deployments.length === 0 ? (
              <EmptyState
                icon={Radio}
                title="No deployments yet"
                description="Select a registered model version above to activate the /predict endpoint."
              />
            ) : (
              <section className="divide-y divide-border rounded-lg border border-border bg-card">
                <div className="px-5 py-4">
                  <h3 className="text-sm font-semibold">Endpoint history ({deployments.length})</h3>
                </div>
                {deployments.map((dep) => (
                  <div
                    key={dep.id}
                    className="flex flex-col gap-3 px-5 py-4 sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div className="space-y-1">
                      <div className="flex items-center gap-2">
                        <Radio
                          className={`size-4 ${dep.status === "active" ? "text-primary" : "text-muted-foreground"}`}
                        />
                        <span className="font-medium">
                          {dep.model_name}{" "}
                          <span className="font-mono text-xs text-muted-foreground">
                            v{dep.model_version}
                          </span>
                        </span>
                        <StatusBadge status={dep.status} />
                      </div>
                      <p className="font-mono text-xs text-muted-foreground">
                        POST {dep.endpoint} · updated {formatDateTime(dep.updated_at)}
                      </p>
                    </div>
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={!isOnline || toggleMutation.isPending}
                      onClick={() =>
                        toggleMutation.mutate({
                          id: dep.id,
                          status: dep.status === "active" ? "inactive" : "active",
                        })
                      }
                    >
                      <Power className="mr-1.5 size-3.5" />
                      {dep.status === "active" ? "Deactivate" : "Activate"}
                    </Button>
                  </div>
                ))}
              </section>
            )}
          </div>

          <section className="rounded-lg border border-border bg-card p-5 xl:col-span-2">
            <div className="mb-4">
              <p className="font-mono text-[10px] uppercase text-primary">Live inference</p>
              <h3 className="text-sm font-semibold">Prediction tester</h3>
              {targetModel ? (
                <p className="text-xs text-muted-foreground">
                  {targetModel.model_name} v{targetModel.version} ({targetModel.task})
                </p>
              ) : null}
            </div>

            {targetModel ? (
              <form onSubmit={handlePredict} className="space-y-3">
                <div className="grid gap-3 sm:grid-cols-2">
                  {targetModel.feature_names.map((feat) => (
                    <div key={feat} className="space-y-1">
                      <Label htmlFor={`pred-${feat}`} className="font-mono text-[11px]">
                        {feat}
                      </Label>
                      <Input
                        id={`pred-${feat}`}
                        value={featureValues[feat] ?? ""}
                        onChange={(e) =>
                          setFeatureValues((prev) => ({ ...prev, [feat]: e.target.value }))
                        }
                      />
                    </div>
                  ))}
                </div>
                <Button
                  type="submit"
                  className="w-full"
                  disabled={!isOnline || predictMutation.isPending}
                >
                  <Send className="mr-1.5 size-3.5" />
                  {predictMutation.isPending ? "Running inference…" : "Run prediction"}
                </Button>
              </form>
            ) : (
              <p className="text-xs text-muted-foreground">No models available for inference.</p>
            )}

            {testError ? (
              <div className="mt-3">
                <ErrorNotice message={testError} />
              </div>
            ) : null}

            {prediction ? (
              <div className="mt-4 space-y-3 rounded-md border border-primary/40 bg-primary/5 p-4">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] uppercase text-muted-foreground">
                    Prediction output
                  </span>
                  <StatusBadge status={prediction.drift_status ?? "low"} />
                </div>
                <p className="font-mono text-2xl font-semibold text-primary">
                  {String(prediction.prediction)}
                </p>
                <div className="flex flex-wrap gap-3 font-mono text-[11px] text-muted-foreground">
                  <span>latency {prediction.latency_ms.toFixed(2)} ms</span>
                  <span>drift {prediction.drift_score.toFixed(3)}</span>
                  {prediction.anomaly_score !== null && prediction.anomaly_score !== undefined ? (
                    <span>score {prediction.anomaly_score.toFixed(3)}</span>
                  ) : null}
                </div>
                {prediction.probabilities ? (
                  <div className="space-y-1.5 border-t border-border/60 pt-3">
                    {Object.entries(prediction.probabilities).map(([label, prob]) => (
                      <div key={label} className="space-y-0.5">
                        <div className="flex justify-between font-mono text-[10px]">
                          <span>{label}</span>
                          <span>{(prob * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                          <div
                            className="h-full bg-primary"
                            style={{ width: `${Math.min(100, prob * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                ) : null}
              </div>
            ) : null}
          </section>
        </div>
      )}
    </PageFrame>
  );
}
