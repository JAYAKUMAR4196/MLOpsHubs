import { useEffect, useState, type FormEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { FlaskConical, Play, Sparkles } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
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
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { ALGORITHM_OPTIONS, mlopsApi, type AutoMLResult, type TaskType } from "@/lib/mlops-api";
import {
  EmptyState,
  ErrorNotice,
  LoadingPanel,
  OfflineBanner,
  PageFrame,
  StatusBadge,
  TaskBadge,
  formatDateTime,
  formatMetric,
  useMlopsWorkspace,
} from "./shared";

export function ExperimentsPage() {
  const { isOnline, isChecking, isDataLoading, datasets, experiments, retryAll } =
    useMlopsWorkspace();

  const [datasetId, setDatasetId] = useState("");
  const [modelName, setModelName] = useState("");
  const [task, setTask] = useState<TaskType>("classification");
  const [algorithm, setAlgorithm] = useState("random_forest");
  const [testSize, setTestSize] = useState("0.2");
  const [taskFilter, setTaskFilter] = useState<string>("all");
  const [formError, setFormError] = useState<string | null>(null);
  const [autoMlResult, setAutoMlResult] = useState<AutoMLResult | null>(null);

  const autoMlMutation = useMutation({
    mutationFn: () =>
      mlopsApi.runAutoML({
        dataset_id: datasetId,
        model_prefix: modelName.trim() || "automl",
        task,
        test_size: Number.parseFloat(testSize) || 0.2,
      }),
    onSuccess: (res) => {
      setAutoMlResult(res);
      toast.success(
        `AutoML complete! Best: ${res.best_algorithm} (score ${res.best_score.toFixed(4)})`,
      );
      setFormError(null);
    },
    onError: (err: Error) => {
      setFormError(err.message);
      toast.error(err.message);
    },
  });

  useEffect(() => {
    if (!datasetId && datasets.length > 0) {
      const first = datasets[0]!;
      setDatasetId(first.id);
      setTask(first.task);
      setAlgorithm(ALGORITHM_OPTIONS[first.task][0]!.value);
      if (!modelName) {
        setModelName(`${first.name}-model`);
      }
    }
  }, [datasets, datasetId, modelName]);

  const handleDatasetChange = (id: string) => {
    setDatasetId(id);
    const ds = datasets.find((d) => d.id === id);
    if (ds) {
      setTask(ds.task);
      setAlgorithm(ALGORITHM_OPTIONS[ds.task][0]!.value);
      setModelName(`${ds.name}-${ALGORITHM_OPTIONS[ds.task][0]!.value.replace(/_/g, "-")}`);
    }
  };

  const trainMutation = useMutation({
    mutationFn: () =>
      mlopsApi.train({
        dataset_id: datasetId,
        model_name: modelName.trim(),
        task,
        algorithm,
        test_size: Number.parseFloat(testSize) || 0.2,
      }),
    onSuccess: (model) => {
      toast.success(
        `Trained ${model.model_name} v${model.version} (${formatMetric(model.metrics, model.task)})`,
      );
      setFormError(null);
    },
    onError: (err: Error) => {
      setFormError(err.message);
      toast.error(err.message);
    },
  });

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    setFormError(null);
    if (!isOnline) {
      setFormError("Connect to the FastAPI ML service to run real scikit-learn training.");
      return;
    }
    if (!datasetId) {
      setFormError("Select a dataset version to train on.");
      return;
    }
    if (modelName.trim().length < 2) {
      setFormError("Model name must be at least 2 characters.");
      return;
    }
    trainMutation.mutate();
  };

  const filteredRuns =
    taskFilter === "all" ? experiments : experiments.filter((e) => e.task === taskFilter);

  const comparisonData = filteredRuns
    .slice(0, 8)
    .reverse()
    .map((run) => ({
      name: `${run.model_name.slice(0, 14)} v${run.model_version}`,
      duration_ms: run.duration_ms,
      score:
        run.task === "classification"
          ? Math.round((run.metrics.accuracy ?? 0) * 100)
          : run.task === "regression"
            ? Math.round((run.metrics.r2 ?? 0) * 100)
            : Math.round((1 - (run.metrics.outlier_rate ?? 0)) * 100),
    }));

  return (
    <PageFrame
      eyebrow="Reproducible runs"
      title="Experiments"
      description="Train real scikit-learn models and track dataset versions, parameters, metrics, and runtime."
    >
      {!isChecking && !isOnline ? <OfflineBanner onRetry={retryAll} /> : null}

      <section className="rounded-lg border border-border bg-card p-5">
        <div className="mb-4 flex items-center gap-2">
          <Play className="size-4 text-primary" />
          <h3 className="text-sm font-semibold">Launch training run</h3>
        </div>
        <form onSubmit={handleSubmit} className="grid gap-4 md:grid-cols-2 xl:grid-cols-5">
          <div className="space-y-1.5">
            <Label htmlFor="train-dataset" className="text-xs">
              Dataset version
            </Label>
            <Select value={datasetId} onValueChange={handleDatasetChange}>
              <SelectTrigger id="train-dataset">
                <SelectValue placeholder="Choose dataset" />
              </SelectTrigger>
              <SelectContent>
                {datasets.map((ds) => (
                  <SelectItem key={ds.id} value={ds.id}>
                    {ds.name} (v{ds.version})
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="train-name" className="text-xs">
              Model name
            </Label>
            <Input
              id="train-name"
              placeholder="e.g. iris-rf"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="train-algo" className="text-xs">
              Algorithm ({task.replace("_", " ")})
            </Label>
            <Select value={algorithm} onValueChange={setAlgorithm}>
              <SelectTrigger id="train-algo">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {ALGORITHM_OPTIONS[task].map((opt) => (
                  <SelectItem key={opt.value} value={opt.value}>
                    {opt.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="train-split" className="text-xs">
              Test split ratio
            </Label>
            <Input
              id="train-split"
              type="number"
              step="0.05"
              min="0.1"
              max="0.5"
              value={testSize}
              onChange={(e) => setTestSize(e.target.value)}
            />
          </div>
          <div className="flex items-end gap-2">
            <Button
              type="submit"
              className="flex-1"
              disabled={
                !isOnline ||
                trainMutation.isPending ||
                autoMlMutation.isPending ||
                datasets.length === 0
              }
            >
              {trainMutation.isPending ? "Training…" : "Train"}
            </Button>
            <Button
              type="button"
              variant="outline"
              disabled={
                !isOnline ||
                autoMlMutation.isPending ||
                trainMutation.isPending ||
                datasets.length === 0
              }
              onClick={() => autoMlMutation.mutate()}
              title="Train and compare every supported algorithm for this dataset"
            >
              <Sparkles className="mr-1.5 size-3.5" />
              {autoMlMutation.isPending ? "Running…" : "AutoML"}
            </Button>
          </div>
        </form>
        {formError ? (
          <div className="mt-3">
            <ErrorNotice message={formError} />
          </div>
        ) : null}
        {autoMlResult ? (
          <div className="mt-4 rounded-md border border-primary/40 bg-primary/5 p-4">
            <div className="mb-2 flex items-center justify-between">
              <p className="font-mono text-[10px] uppercase text-primary">
                AutoML Leaderboard — Winner: {autoMlResult.best_algorithm} (
                {autoMlResult.best_score.toFixed(4)})
              </p>
              <span className="font-mono text-[10px] text-muted-foreground">
                {autoMlResult.leaderboard.length} models trained
              </span>
            </div>
            <div className="divide-y divide-border/60 text-xs">
              {autoMlResult.leaderboard.map((item, idx) => (
                <div key={item.model_id} className="flex items-center justify-between py-1.5">
                  <span className="font-medium">
                    #{idx + 1} {item.algorithm}{" "}
                    <span className="font-mono text-[10px] text-muted-foreground">
                      v{item.version}
                    </span>
                  </span>
                  <span className="font-mono text-muted-foreground">
                    score {item.score.toFixed(4)} · {item.duration_ms.toFixed(1)} ms
                  </span>
                </div>
              ))}
            </div>
          </div>
        ) : null}
      </section>

      {isDataLoading ? (
        <LoadingPanel rows={5} />
      ) : experiments.length === 0 ? (
        <EmptyState
          icon={FlaskConical}
          title="No experiments recorded"
          description="Select a dataset above and launch your first scikit-learn training run."
        />
      ) : (
        <>
          <section className="rounded-lg border border-border bg-card p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold">Run score comparison</h3>
                <p className="text-xs text-muted-foreground">
                  Normalized quality score (Accuracy% / R²% / Inlier%) across recent runs
                </p>
              </div>
              <Select value={taskFilter} onValueChange={setTaskFilter}>
                <SelectTrigger className="w-[180px]">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">All tasks</SelectItem>
                  <SelectItem value="classification">Classification</SelectItem>
                  <SelectItem value="regression">Regression</SelectItem>
                  <SelectItem value="anomaly_detection">Anomaly detection</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="h-[220px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparisonData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                  <XAxis
                    dataKey="name"
                    tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                    width={36}
                  />
                  <Tooltip
                    contentStyle={{
                      background: "var(--popover)",
                      borderColor: "var(--border)",
                      borderRadius: 6,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="score" fill="var(--chart-1)" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="overflow-hidden rounded-lg border border-border bg-card">
            <div className="border-b border-border px-5 py-4">
              <h3 className="text-sm font-semibold">Experiment history ({filteredRuns.length})</h3>
            </div>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Model</TableHead>
                    <TableHead>Dataset</TableHead>
                    <TableHead>Task</TableHead>
                    <TableHead>Algorithm</TableHead>
                    <TableHead>Metrics</TableHead>
                    <TableHead>Duration</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead>Created</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {filteredRuns.map((run) => (
                    <TableRow key={run.id}>
                      <TableCell>
                        <p className="font-medium">{run.model_name}</p>
                        <p className="font-mono text-[10px] text-muted-foreground">
                          v{run.model_version}
                        </p>
                      </TableCell>
                      <TableCell className="text-xs">
                        {run.dataset_name}{" "}
                        <span className="font-mono text-muted-foreground">
                          v{run.dataset_version}
                        </span>
                      </TableCell>
                      <TableCell>
                        <TaskBadge task={run.task} />
                      </TableCell>
                      <TableCell className="text-xs text-muted-foreground">
                        {run.algorithm ?? "—"}
                      </TableCell>
                      <TableCell className="font-mono text-xs">
                        {formatMetric(run.metrics, run.task)}
                      </TableCell>
                      <TableCell className="font-mono text-xs text-muted-foreground">
                        {run.duration_ms.toFixed(1)} ms
                      </TableCell>
                      <TableCell>
                        <StatusBadge status={run.status ?? "completed"} />
                      </TableCell>
                      <TableCell className="text-xs text-muted-foreground">
                        {formatDateTime(run.created_at)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </section>
        </>
      )}
    </PageFrame>
  );
}
