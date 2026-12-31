import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import {
  Activity,
  ArrowRight,
  BookOpen,
  Boxes,
  Check,
  CheckCircle2,
  ChevronRight,
  Copy,
  Database,
  FlaskConical,
  Play,
  Rocket,
  Sparkles,
  Terminal,
  Workflow,
} from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { START_TOUR_EVENT } from "@/components/app-tour";
import { mlopsApi, type PredictionResult } from "@/lib/mlops-api";
import {
  OfflineBanner,
  StatusBadge,
  TaskBadge,
  formatDateTime,
  formatMetric,
  useMlopsWorkspace,
} from "./shared";

type StageId = "data" | "train" | "evaluate" | "register" | "deploy" | "monitor";

export function DashboardPage() {
  const { isOnline, isChecking, datasets, experiments, models, deployments, monitoring, retryAll } =
    useMlopsWorkspace();
  const [activeStage, setActiveStage] = useState<StageId>("data");
  const [quickFeatures, setQuickFeatures] = useState("5.1, 3.5, 1.4, 0.2");
  const [quickPred, setQuickPred] = useState<PredictionResult | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);

  const copyCommand = async (key: string, command: string) => {
    try {
      await navigator.clipboard.writeText(command);
      setCopiedCmd(key);
      toast.success("Command copied");
      window.setTimeout(() => setCopiedCmd(null), 1500);
    } catch {
      toast.error("Could not copy to clipboard");
    }
  };

  const primaryDataset = datasets[0];
  const latestExperiment = experiments[0];
  const productionModel = models.find((m) => m.status === "production") ?? models[0];
  const activeDeployment = deployments.find((d) => d.status === "active") ?? deployments[0];

  const autoMlMutation = useMutation({
    mutationFn: () => {
      if (!primaryDataset) throw new Error("Upload a dataset first.");
      return mlopsApi.runAutoML({
        dataset_id: primaryDataset.id,
        model_prefix: `${primaryDataset.name}-studio`,
        task: primaryDataset.task,
      });
    },
    onSuccess: (res) => {
      toast.success(
        `AutoML finished! Winner: ${res.best_algorithm} (score ${res.best_score.toFixed(3)})`,
      );
      setActiveStage("evaluate");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const deployMutation = useMutation({
    mutationFn: (modelId: string) => mlopsApi.deploy(modelId, "/predict"),
    onSuccess: (dep) => {
      toast.success(`Deployed ${dep.model_name} v${dep.model_version} to ${dep.endpoint}`);
      setActiveStage("deploy");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const quickPredictMutation = useMutation({
    mutationFn: () => {
      const parsed = quickFeatures
        .split(",")
        .map((v) => Number(v.trim()))
        .filter((n) => !Number.isNaN(n));
      if (parsed.length === 0) throw new Error("Enter comma-separated numeric feature values.");
      return mlopsApi.predict(activeDeployment?.model_id ?? null, parsed);
    },
    onSuccess: (res) => {
      setQuickPred(res);
      toast.success(`Prediction: ${String(res.prediction)} (${res.latency_ms.toFixed(1)} ms)`);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const stages: Array<{
    id: StageId;
    step: string;
    label: string;
    summary: string;
    status: string;
    icon: typeof Database;
    route: "/datasets" | "/experiments" | "/models" | "/deployments" | "/monitoring";
  }> = [
    {
      id: "data",
      step: "01",
      label: "Data",
      summary: `${datasets.length} versioned source${datasets.length === 1 ? "" : "s"}`,
      status: datasets.length > 0 ? "ready" : "empty",
      icon: Database,
      route: "/datasets",
    },
    {
      id: "train",
      step: "02",
      label: "Train",
      summary: latestExperiment ? (latestExperiment.algorithm ?? latestExperiment.task) : "No runs",
      status: experiments.length > 0 ? "completed" : "pending",
      icon: FlaskConical,
      route: "/experiments",
    },
    {
      id: "evaluate",
      step: "03",
      label: "Evaluate",
      summary: latestExperiment
        ? formatMetric(latestExperiment.metrics, latestExperiment.task)
        : "No metrics",
      status: latestExperiment ? "ok" : "pending",
      icon: Sparkles,
      route: "/experiments",
    },
    {
      id: "register",
      step: "04",
      label: "Register",
      summary: `${models.length} model version${models.length === 1 ? "" : "s"}`,
      status: productionModel ? "production" : "staging",
      icon: Boxes,
      route: "/models",
    },
    {
      id: "deploy",
      step: "05",
      label: "Deploy",
      summary: activeDeployment ? activeDeployment.endpoint : "Not serving",
      status: activeDeployment?.status === "active" ? "active" : "inactive",
      icon: Workflow,
      route: "/deployments",
    },
    {
      id: "monitor",
      step: "06",
      label: "Monitor",
      summary: `Drift ${monitoring.drift_score.toFixed(2)}`,
      status: monitoring.drift_status ?? (monitoring.drift_score >= 0.25 ? "moderate" : "low"),
      icon: Activity,
      route: "/monitoring",
    },
  ];

  const currentStage = stages.find((s) => s.id === activeStage) ?? stages[0]!;

  return (
    <div className="space-y-8">
      {/* Studio Header */}
      <section className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-primary/25 bg-accent px-3 py-1 font-mono text-[10px] font-semibold tracking-wider uppercase text-primary">
            Interactive ML Workflow
          </span>
          <h1 className="mt-3 text-3xl font-bold tracking-tight text-foreground sm:text-4xl">
            Pipeline Studio
          </h1>
          <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
            Click any stage below to inspect live state, run AutoML, promote models, or send
            real-time predictions straight through the FastAPI backend.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            variant="outline"
            disabled={!isOnline || autoMlMutation.isPending || !primaryDataset}
            onClick={() => autoMlMutation.mutate()}
          >
            <Sparkles className="mr-1.5 size-3.5 text-primary" />
            {autoMlMutation.isPending ? "Running AutoML…" : "Run AutoML"}
          </Button>
          <Button asChild size="sm">
            <Link to="/datasets">
              Upload CSV
              <ArrowRight className="ml-1.5 size-3.5" />
            </Link>
          </Button>
        </div>
      </section>

      {!isChecking && !isOnline ? <OfflineBanner onRetry={retryAll} /> : null}

      {/* 6-Stage Horizontal Pipeline Canvas */}
      <section aria-label="ML Pipeline Stages" className="overflow-x-auto pb-2">
        <div className="grid min-w-[820px] grid-cols-6 items-stretch gap-3">
          {stages.map((stage, idx) => {
            const Icon = stage.icon;
            const selected = stage.id === activeStage;
            return (
              <div key={stage.id} className="relative flex items-stretch">
                <button
                  type="button"
                  onClick={() => setActiveStage(stage.id)}
                  className={`card-elevated flex w-full flex-col justify-between rounded-xl border p-4 text-left transition-all ${
                    selected
                      ? "border-primary bg-card ring-2 ring-primary/20"
                      : "border-border bg-card hover:border-primary/40"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`font-mono text-[10px] font-semibold ${
                        selected ? "text-primary" : "text-muted-foreground"
                      }`}
                    >
                      {stage.step}
                    </span>
                    <div
                      className={`grid size-8 place-items-center rounded-lg ${
                        selected
                          ? "bg-primary text-primary-foreground"
                          : "bg-muted text-muted-foreground"
                      }`}
                    >
                      <Icon className="size-4" />
                    </div>
                  </div>
                  <div className="mt-4">
                    <div className="text-sm font-semibold text-foreground">{stage.label}</div>
                    <div className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">
                      {stage.summary}
                    </div>
                  </div>
                  <div className="mt-3">
                    <StatusBadge status={stage.status} />
                  </div>
                </button>
                {idx < stages.length - 1 ? (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute top-1/2 -right-2.5 z-10 grid size-5 -translate-y-1/2 place-items-center rounded-full border border-border bg-card text-muted-foreground"
                  >
                    <ChevronRight className="size-3" />
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      </section>

      {/* Active Stage Workbench */}
      <section className="card-elevated rounded-2xl border border-border bg-card p-6 sm:p-8">
        <div className="mb-6 flex flex-col gap-3 border-b border-border pb-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <div className="grid size-10 place-items-center rounded-xl bg-accent text-primary">
              <currentStage.icon className="size-5" />
            </div>
            <div>
              <p className="font-mono text-[10px] font-semibold tracking-wider uppercase text-primary">
                Stage {currentStage.step} · Active Inspector
              </p>
              <h2 className="text-xl font-bold tracking-tight">{currentStage.label} workbench</h2>
            </div>
          </div>
          <Button asChild variant="outline" size="sm">
            <Link to={currentStage.route}>
              Open full {currentStage.label.toLowerCase()} view
              <ArrowRight className="ml-1.5 size-3.5" />
            </Link>
          </Button>
        </div>

        {activeStage === "data" ? (
          <div className="grid gap-4 md:grid-cols-3">
            {datasets.slice(0, 3).map((ds) => (
              <div
                key={ds.id}
                className="flex flex-col justify-between rounded-xl border border-border bg-background p-4"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[10px] font-semibold text-primary">
                      v{ds.version}
                    </span>
                    <TaskBadge task={ds.task} />
                  </div>
                  <h3 className="mt-2 font-semibold text-foreground">{ds.name}</h3>
                  <p className="mt-1 text-xs text-muted-foreground">
                    {ds.row_count} rows · {ds.feature_names.length} features
                    {ds.target_name ? ` · target: ${ds.target_name}` : ""}
                  </p>
                </div>
                <div className="mt-4 flex flex-wrap gap-1">
                  {ds.feature_names.slice(0, 4).map((f) => (
                    <span
                      key={f}
                      className="rounded border border-border bg-card px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground"
                    >
                      {f}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        ) : null}

        {activeStage === "train" ? (
          <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
            <div className="space-y-1.5">
              <p className="text-sm font-semibold">
                Train scikit-learn pipelines on{" "}
                <span className="text-primary">{primaryDataset?.name ?? "your dataset"}</span>
              </p>
              <p className="max-w-xl text-xs text-muted-foreground">
                Supports Classification (Random Forest, Logistic Regression, Decision Tree, SVM,
                Gradient Boosting), Regression (Linear, Ridge, Random Forest, Decision Tree,
                Gradient Boosting), and Anomaly Detection (Isolation Forest, LOF, One-Class SVM).
              </p>
            </div>
            <div className="flex shrink-0 flex-wrap gap-2">
              <Button
                disabled={!isOnline || autoMlMutation.isPending || !primaryDataset}
                onClick={() => autoMlMutation.mutate()}
              >
                <Sparkles className="mr-1.5 size-3.5" />
                {autoMlMutation.isPending ? "Benchmarking…" : "Run AutoML sweep"}
              </Button>
              <Button asChild variant="outline">
                <Link to="/experiments">Custom training run</Link>
              </Button>
            </div>
          </div>
        ) : null}

        {activeStage === "evaluate" ? (
          <div className="divide-y divide-border rounded-xl border border-border bg-background">
            {experiments.slice(0, 5).map((run) => (
              <div
                key={run.id}
                className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-sm"
              >
                <div className="min-w-0">
                  <p className="font-medium text-foreground">
                    {run.model_name}{" "}
                    <span className="font-mono text-xs text-muted-foreground">
                      v{run.model_version}
                    </span>
                  </p>
                  <p className="text-xs text-muted-foreground">
                    {run.algorithm ?? run.task} · {run.duration_ms.toFixed(1)} ms ·{" "}
                    {formatDateTime(run.created_at)}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <TaskBadge task={run.task} />
                  <span className="rounded-md border border-border bg-card px-2 py-1 font-mono text-xs font-medium text-foreground">
                    {formatMetric(run.metrics, run.task)}
                  </span>
                </div>
              </div>
            ))}
          </div>
        ) : null}

        {activeStage === "register" ? (
          <div className="grid gap-4 md:grid-cols-3">
            {models.slice(0, 3).map((m) => (
              <div
                key={m.id}
                className="flex flex-col justify-between rounded-xl border border-border bg-background p-4"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[10px] font-semibold text-primary">
                      v{m.version}
                    </span>
                    <StatusBadge status={m.status} />
                  </div>
                  <h3 className="mt-2 font-semibold">{m.model_name}</h3>
                  <p className="text-xs text-muted-foreground">{m.algorithm}</p>
                  <p className="mt-2 font-mono text-xs text-foreground">
                    {formatMetric(m.metrics, m.task)}
                  </p>
                </div>
                <Button
                  size="sm"
                  className="mt-4 w-full"
                  disabled={!isOnline || deployMutation.isPending}
                  onClick={() => deployMutation.mutate(m.id)}
                >
                  <Rocket className="mr-1.5 size-3.5" />
                  Deploy to /predict
                </Button>
              </div>
            ))}
          </div>
        ) : null}

        {activeStage === "deploy" ? (
          <div className="grid gap-6 md:grid-cols-2">
            <div className="space-y-2 rounded-xl border border-border bg-background p-5">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="size-4 text-chart-2" />
                <span className="font-semibold">
                  {activeDeployment
                    ? `${activeDeployment.model_name} v${activeDeployment.model_version}`
                    : "No active deployment"}
                </span>
              </div>
              <p className="font-mono text-xs text-muted-foreground">
                POST {activeDeployment?.endpoint ?? "/predict"}
              </p>
              <div className="pt-2">
                <label
                  htmlFor="studio-features"
                  className="mb-1 block font-mono text-[10px] uppercase text-muted-foreground"
                >
                  Feature vector (comma-separated)
                </label>
                <div className="flex gap-2">
                  <Input
                    id="studio-features"
                    value={quickFeatures}
                    onChange={(e) => setQuickFeatures(e.target.value)}
                    className="font-mono text-xs"
                  />
                  <Button
                    disabled={!isOnline || quickPredictMutation.isPending}
                    onClick={() => quickPredictMutation.mutate()}
                  >
                    <Play className="mr-1 size-3.5" />
                    Predict
                  </Button>
                </div>
              </div>
            </div>
            <div className="flex flex-col justify-center rounded-xl border border-dashed border-border bg-background p-5">
              {quickPred ? (
                <div className="space-y-1.5">
                  <span className="font-mono text-[10px] uppercase text-primary">
                    Live response
                  </span>
                  <div className="font-mono text-3xl font-bold text-foreground">
                    {String(quickPred.prediction)}
                  </div>
                  <p className="font-mono text-xs text-muted-foreground">
                    latency {quickPred.latency_ms.toFixed(2)} ms · drift{" "}
                    {quickPred.drift_score.toFixed(3)} ({quickPred.drift_status ?? "low"})
                  </p>
                </div>
              ) : (
                <p className="text-center text-xs text-muted-foreground">
                  Send a test vector on the left to inspect real-time prediction output, latency,
                  and drift score.
                </p>
              )}
            </div>
          </div>
        ) : null}

        {activeStage === "monitor" ? (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-border bg-background p-4">
              <p className="font-mono text-[10px] uppercase text-muted-foreground">
                Logged requests
              </p>
              <p className="mt-1 font-mono text-2xl font-bold">
                {monitoring.request_count.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl border border-border bg-background p-4">
              <p className="font-mono text-[10px] uppercase text-muted-foreground">Error count</p>
              <p className="mt-1 font-mono text-2xl font-bold">{monitoring.error_count}</p>
            </div>
            <div className="rounded-xl border border-border bg-background p-4">
              <p className="font-mono text-[10px] uppercase text-muted-foreground">
                Mean / P95 latency
              </p>
              <p className="mt-1 font-mono text-2xl font-bold">
                {monitoring.latency_ms.toFixed(1)}{" "}
                <span className="text-sm font-normal text-muted-foreground">ms</span>
              </p>
            </div>
            <div className="rounded-xl border border-border bg-background p-4">
              <p className="font-mono text-[10px] uppercase text-muted-foreground">Drift score</p>
              <div className="mt-1 flex items-center gap-2">
                <span className="font-mono text-2xl font-bold">
                  {monitoring.drift_score.toFixed(3)}
                </span>
                <StatusBadge status={monitoring.drift_status ?? "low"} />
              </div>
            </div>
          </div>
        ) : null}
      </section>

      {/* Step-by-Step How-To Instructions */}
      <section className="card-elevated rounded-2xl border border-border bg-card p-6 sm:p-8">
        <div className="mb-6 flex flex-col gap-2 border-b border-border pb-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <div className="grid size-10 place-items-center rounded-xl bg-accent text-primary">
              <BookOpen className="size-5" />
            </div>
            <div>
              <p className="font-mono text-[10px] font-semibold tracking-wider uppercase text-primary">
                Quickstart Guide
              </p>
              <h2 className="text-xl font-bold tracking-tight">How to use MLOpsHub</h2>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-xs text-muted-foreground">
              Follow these 6 steps to run the complete ML lifecycle end-to-end.
            </p>
            <Button
              type="button"
              size="sm"
              onClick={() => window.dispatchEvent(new Event(START_TOUR_EVENT))}
            >
              <Play className="mr-1.5 size-3.5" />
              Start App Tour
            </Button>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {[
            {
              step: "1",
              title: "Upload or pick a dataset",
              body: "Open Datasets to upload a CSV (with a target column for classification/regression) or inspect the 3 built-in datasets: Iris, Diabetes, and Sensor Anomalies.",
              action: "Go to Datasets",
              to: "/datasets" as const,
            },
            {
              step: "2",
              title: "Train a model or run AutoML",
              body: "Open Experiments, pick a dataset version, choose an algorithm (Random Forest, SVM, Ridge, Isolation Forest, etc.), and train — or click AutoML to benchmark all at once.",
              action: "Go to Experiments",
              to: "/experiments" as const,
            },
            {
              step: "3",
              title: "Inspect & promote in Registry",
              body: "Open Models to review evaluation metrics, feature importance bars, and input schemas. Promote the best version to production or archive older runs.",
              action: "Go to Models",
              to: "/models" as const,
            },
            {
              step: "4",
              title: "Deploy to /predict endpoint",
              body: "Click Deploy on any registered model version. Open Deployments to verify the active endpoint, toggle status, or roll back to a previous version.",
              action: "Go to Deployments",
              to: "/deployments" as const,
            },
            {
              step: "5",
              title: "Send live predictions",
              body: "Use the Prediction Tester on Deployments or the JSON playground on API to send real feature payloads and view outputs, probabilities, latency, and drift scores.",
              action: "Open API Playground",
              to: "/api" as const,
            },
            {
              step: "6",
              title: "Monitor & retrain on drift",
              body: "Open Monitoring to inspect request volume, P50/P95/P99 latency, and per-feature drift. Click Test drift alert to send shifted traffic, then run Retrain on drift.",
              action: "Go to Monitoring",
              to: "/monitoring" as const,
            },
          ].map((item) => (
            <div
              key={item.step}
              className="flex flex-col justify-between rounded-xl border border-border bg-background p-4"
            >
              <div>
                <div className="mb-2 flex items-center gap-2">
                  <span className="grid size-6 place-items-center rounded-full bg-primary font-mono text-xs font-bold text-primary-foreground">
                    {item.step}
                  </span>
                  <h3 className="text-sm font-semibold text-foreground">{item.title}</h3>
                </div>
                <p className="text-xs leading-relaxed text-muted-foreground">{item.body}</p>
              </div>
              <Button asChild variant="outline" size="sm" className="mt-4 w-full justify-between">
                <Link to={item.to}>
                  {item.action}
                  <ArrowRight className="size-3.5" />
                </Link>
              </Button>
            </div>
          ))}
        </div>

        {/* Copyable Terminal Commands */}
        <div className="mt-6 grid gap-3 lg:grid-cols-3">
          {[
            {
              key: "local",
              label: "Run ML + UI without Docker",
              cmd: "npm run dev:local",
            },
            {
              key: "docker",
              label: "Start everything with Docker Compose",
              cmd: "docker compose up --build -d",
            },
            {
              key: "curl",
              label: "Test a live prediction via cURL",
              cmd: 'curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d \'{"features": [5.1, 3.5, 1.4, 0.2]}\'',
            },
          ].map((snippet) => (
            <div key={snippet.key} className="rounded-xl border border-border bg-background p-3.5">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase text-muted-foreground">
                  <Terminal className="size-3.5 text-primary" />
                  {snippet.label}
                </span>
                <Button
                  type="button"
                  size="icon"
                  variant="ghost"
                  aria-label={`Copy ${snippet.label}`}
                  className="size-7"
                  onClick={() => void copyCommand(snippet.key, snippet.cmd)}
                >
                  {copiedCmd === snippet.key ? (
                    <Check className="size-3.5 text-chart-2" />
                  ) : (
                    <Copy className="size-3.5" />
                  )}
                </Button>
              </div>
              <pre className="overflow-x-auto rounded-lg border border-border/70 bg-card px-3 py-2 font-mono text-[11px] text-foreground">
                {snippet.cmd}
              </pre>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
