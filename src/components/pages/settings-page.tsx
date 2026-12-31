import { useState, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { CheckCircle2, RefreshCw, RotateCcw, Save, ServerCrash, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  DEFAULT_API_BASE_URL,
  getApiBaseUrl,
  getApiKey,
  getDriftWarnThreshold,
  mlopsApi,
  resetApiBaseUrl,
  setApiBaseUrl,
  setApiKey,
  setDriftWarnThreshold,
} from "@/lib/mlops-api";
import { PageFrame, StatusBadge, useMlopsWorkspace } from "./shared";

export function SettingsPage() {
  const { health, isOnline, retryAll } = useMlopsWorkspace();
  const [urlInput, setUrlInput] = useState(getApiBaseUrl());
  const [keyInput, setKeyInput] = useState(getApiKey());
  const [thresholdInput, setThresholdInput] = useState(String(getDriftWarnThreshold()));
  const [testing, setTesting] = useState(false);

  const sysInfoQuery = useQuery({
    queryKey: ["mlops", "system-info"],
    queryFn: mlopsApi.systemInfo,
    enabled: isOnline,
    retry: false,
  });

  const activityQuery = useQuery({
    queryKey: ["mlops", "activity"],
    queryFn: mlopsApi.activity,
    enabled: isOnline,
    retry: false,
  });

  const resetMutation = useMutation({
    mutationFn: (reseed: boolean) => mlopsApi.resetWorkspace(reseed),
    onSuccess: (res) => {
      toast.success(
        res.reseeded
          ? `Workspace reset to sample data (${res.datasets} datasets, ${res.models} model).`
          : "All previous datasets, models, experiments, and logs have been deleted.",
      );
      retryAll();
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const handleSave = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = urlInput.trim();
    if (!trimmed.startsWith("http://") && !trimmed.startsWith("https://")) {
      toast.error("Service URL must start with http:// or https://");
      return;
    }
    const parsedThreshold = Number.parseFloat(thresholdInput);
    if (Number.isNaN(parsedThreshold) || parsedThreshold < 0.05 || parsedThreshold > 0.95) {
      toast.error("Drift warning threshold must be between 0.05 and 0.95");
      return;
    }
    setApiBaseUrl(trimmed);
    setApiKey(keyInput);
    setDriftWarnThreshold(parsedThreshold);
    toast.success("Workspace settings saved");
    retryAll();
  };

  const handleTest = async () => {
    setTesting(true);
    try {
      setApiBaseUrl(urlInput);
      setApiKey(keyInput);
      const res = await mlopsApi.health();
      toast.success(
        `Connected! ${res.datasets} datasets, ${res.models} models, ${res.active_deployments ?? 0} active endpoints.`,
      );
      retryAll();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Could not reach ML service.");
    } finally {
      setTesting(false);
    }
  };

  return (
    <PageFrame
      eyebrow="Workspace configuration"
      title="Settings"
      description="Configure the Python FastAPI ML service connection, session API key, and drift alert thresholds."
    >
      <div className="grid gap-4 xl:grid-cols-3">
        <section className="rounded-lg border border-border bg-card p-5 xl:col-span-2">
          <form onSubmit={handleSave} className="space-y-5">
            <div className="space-y-1.5">
              <Label htmlFor="settings-api-url">ML service base URL</Label>
              <Input
                id="settings-api-url"
                placeholder="http://localhost:8000"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
              />
              <p className="text-xs text-muted-foreground">
                Default: <code className="font-mono">{DEFAULT_API_BASE_URL}</code> (persisted in
                browser localStorage).
              </p>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="settings-api-key">Optional API key (X-API-Key)</Label>
              <Input
                id="settings-api-key"
                type="password"
                placeholder="Leave blank if MLOPSHUB_API_KEY is not set"
                value={keyInput}
                onChange={(e) => setKeyInput(e.target.value)}
              />
              <p className="text-xs text-muted-foreground">
                Stored in browser memory only and cleared on tab reload—never saved to disk.
              </p>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="settings-drift-threshold">Drift warning threshold</Label>
              <Input
                id="settings-drift-threshold"
                type="number"
                step="0.05"
                min="0.05"
                max="0.95"
                value={thresholdInput}
                onChange={(e) => setThresholdInput(e.target.value)}
              />
              <p className="text-xs text-muted-foreground">
                Scores above this threshold highlight monitoring cards as moderate drift.
              </p>
            </div>

            <div className="flex flex-wrap gap-2 pt-2">
              <Button type="submit">
                <Save className="mr-1.5 size-3.5" />
                Save settings
              </Button>
              <Button type="button" variant="outline" disabled={testing} onClick={handleTest}>
                <RefreshCw className={`mr-1.5 size-3.5 ${testing ? "animate-spin" : ""}`} />
                Test connection
              </Button>
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  resetApiBaseUrl();
                  setUrlInput(DEFAULT_API_BASE_URL);
                  toast.success("Reset ML service URL to default");
                }}
              >
                <RotateCcw className="mr-1.5 size-3.5" />
                Reset URL
              </Button>
            </div>
          </form>

          <div className="mt-6 border-t border-border pt-5">
            <h3 className="text-sm font-semibold text-foreground">Delete previous data</h3>
            <p className="mt-1 text-xs text-muted-foreground">
              Remove previously uploaded datasets, trained models, experiments, deployments,
              prediction logs, and stored artifacts from SQLite and disk.
            </p>
            <div className="mt-3 flex flex-wrap gap-2">
              <Button
                type="button"
                variant="destructive"
                size="sm"
                disabled={!isOnline || resetMutation.isPending}
                onClick={() => {
                  if (
                    window.confirm(
                      "Delete ALL previous datasets, models, experiments, deployments, and logs? This cannot be undone.",
                    )
                  ) {
                    resetMutation.mutate(false);
                  }
                }}
              >
                <Trash2 className="mr-1.5 size-3.5" />
                {resetMutation.isPending ? "Clearing…" : "Clear all data"}
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={!isOnline || resetMutation.isPending}
                onClick={() => {
                  if (
                    window.confirm(
                      "Delete all previous data and restore the 3 built-in sample datasets + Iris model?",
                    )
                  ) {
                    resetMutation.mutate(true);
                  }
                }}
              >
                <RotateCcw className="mr-1.5 size-3.5" />
                Reset to sample data
              </Button>
            </div>
          </div>
        </section>

        <section className="space-y-4 rounded-lg border border-border bg-card p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold">Service diagnostics</h3>
            <StatusBadge status={isOnline ? "ok" : "inactive"} />
          </div>
          {isOnline && health.data ? (
            <div className="space-y-2.5 text-xs">
              <div className="flex items-center gap-2 text-primary">
                <CheckCircle2 className="size-4" />
                <span>FastAPI service reachable</span>
              </div>
              <div className="divide-y divide-border rounded-md border border-border bg-background/40">
                <div className="flex justify-between px-3 py-2">
                  <span className="text-muted-foreground">Datasets</span>
                  <span className="font-mono">{health.data.datasets}</span>
                </div>
                <div className="flex justify-between px-3 py-2">
                  <span className="text-muted-foreground">Models</span>
                  <span className="font-mono">{health.data.models}</span>
                </div>
                <div className="flex justify-between px-3 py-2">
                  <span className="text-muted-foreground">Active endpoints</span>
                  <span className="font-mono">{health.data.active_deployments ?? 0}</span>
                </div>
                <div className="flex justify-between px-3 py-2">
                  <span className="text-muted-foreground">Logged predictions</span>
                  <span className="font-mono">{health.data.request_count ?? 0}</span>
                </div>
                <div className="flex justify-between px-3 py-2">
                  <span className="text-muted-foreground">API key required</span>
                  <span className="font-mono">{health.data.api_key_required ? "Yes" : "No"}</span>
                </div>
                {sysInfoQuery.data ? (
                  <>
                    <div className="flex justify-between px-3 py-2">
                      <span className="text-muted-foreground">Runtime</span>
                      <span className="font-mono">
                        Python {sysInfoQuery.data.python_version} · {sysInfoQuery.data.cpu_count}{" "}
                        CPU
                      </span>
                    </div>
                    <div className="flex justify-between px-3 py-2">
                      <span className="text-muted-foreground">Accelerator</span>
                      <span className="font-mono">
                        {sysInfoQuery.data.gpu_available ? "GPU / CUDA" : "CPU only"}
                      </span>
                    </div>
                    <div className="flex justify-between px-3 py-2">
                      <span className="text-muted-foreground">SQLite DB size</span>
                      <span className="font-mono">{sysInfoQuery.data.db_size_kb} KB</span>
                    </div>
                    <div className="flex justify-between px-3 py-2">
                      <span className="text-muted-foreground">ML stack</span>
                      <span className="font-mono">sklearn {sysInfoQuery.data.sklearn_version}</span>
                    </div>
                  </>
                ) : null}
              </div>
              {activityQuery.data && activityQuery.data.length > 0 ? (
                <div className="pt-2">
                  <p className="mb-1.5 font-mono text-[10px] uppercase text-muted-foreground">
                    Recent activity
                  </p>
                  <div className="max-h-[160px] divide-y divide-border overflow-y-auto rounded-md border border-border bg-background/40">
                    {activityQuery.data.slice(0, 8).map((item) => (
                      <div key={item.id} className="px-3 py-2 text-[11px]">
                        <span className="font-mono text-primary">{item.action}</span>{" "}
                        <span className="text-muted-foreground">
                          ({item.resource_type}: {item.resource_id.slice(0, 18)})
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : null}
            </div>
          ) : (
            <div className="space-y-3 text-xs text-muted-foreground">
              <div className="flex items-center gap-2 text-chart-5">
                <ServerCrash className="size-4" />
                <span className="font-medium text-foreground">Backend unreachable</span>
              </div>
              <div className="space-y-2 rounded-lg border border-border bg-background p-3">
                <p className="font-mono text-[10px] font-semibold uppercase text-primary">
                  Option 1 · Run without Docker
                </p>
                <pre className="overflow-x-auto rounded bg-card px-2.5 py-1.5 font-mono text-[11px] text-foreground">
                  npm run dev:local
                </pre>
                <p className="text-[11px]">
                  Starts Python FastAPI + scikit-learn on port{" "}
                  <code className="font-mono">8000</code> and the UI on{" "}
                  <code className="font-mono">5173</code> automatically.
                </p>
              </div>
              <div className="space-y-2 rounded-lg border border-border bg-background p-3">
                <p className="font-mono text-[10px] font-semibold uppercase text-muted-foreground">
                  Option 2 · Backend only (No Docker)
                </p>
                <pre className="overflow-x-auto rounded bg-card px-2.5 py-1.5 font-mono text-[11px] text-foreground">
                  cd ml-service && .venv/bin/uvicorn app.main:app --port 8000
                </pre>
              </div>
              <div className="space-y-2 rounded-lg border border-border bg-background p-3">
                <p className="font-mono text-[10px] font-semibold uppercase text-muted-foreground">
                  Option 3 · With Docker Compose
                </p>
                <pre className="overflow-x-auto rounded bg-card px-2.5 py-1.5 font-mono text-[11px] text-foreground">
                  docker compose up --build -d
                </pre>
              </div>
            </div>
          )}
        </section>
      </div>
    </PageFrame>
  );
}
