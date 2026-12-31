import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Activity, AlertTriangle, Gauge, RefreshCw, Sparkles, Zap } from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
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
import { getDriftWarnThreshold, mlopsApi } from "@/lib/mlops-api";
import {
  MetricCard,
  OfflineBanner,
  PageFrame,
  StatusBadge,
  formatDateTime,
  useMlopsWorkspace,
} from "./shared";

export function MonitoringPage() {
  const { isOnline, isChecking, monitoring, deployments, retryAll } = useMlopsWorkspace();
  const [driftMode, setDriftMode] = useState(false);

  const activeDeployment = deployments.find((d) => d.status === "active");
  const warnThreshold = getDriftWarnThreshold();

  const simulateMutation = useMutation({
    mutationFn: (withDrift: boolean) =>
      mlopsApi.simulateTraffic(activeDeployment?.model_id ?? null, 12, withDrift ? 2.4 : 0.0),
    onSuccess: (items, withDrift) => {
      toast.success(
        `Sent ${items.length} real ${withDrift ? "drifted" : "baseline"} inference requests.`,
      );
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const retrainMutation = useMutation({
    mutationFn: () => mlopsApi.retrainOnDrift(activeDeployment?.model_id ?? null, true),
    onSuccess: (model) => {
      toast.success(`Retrained ${model.model_name} v${model.version} from monitoring.`);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const insightsQuery = useQuery({
    queryKey: ["mlops", "insights"],
    queryFn: mlopsApi.insights,
    enabled: isOnline,
    retry: false,
  });

  const driftTone =
    monitoring.drift_score >= 0.6
      ? "destructive"
      : monitoring.drift_score >= warnThreshold
        ? "warning"
        : "primary";

  const errorRate =
    monitoring.error_rate ??
    (monitoring.request_count > 0
      ? Number(((monitoring.error_count / monitoring.request_count) * 100).toFixed(2))
      : 0);

  return (
    <PageFrame
      eyebrow="Production signals"
      title="Monitoring"
      description="Observe request volume, prediction distribution, latency, error rates, and input data drift."
      actions={
        <div className="flex flex-wrap gap-2">
          <Button
            size="sm"
            variant="outline"
            disabled={!isOnline || simulateMutation.isPending}
            onClick={() => {
              setDriftMode(false);
              simulateMutation.mutate(false);
            }}
          >
            <Zap className="mr-1.5 size-3.5" />
            {simulateMutation.isPending && !driftMode ? "Sending…" : "Send 12 requests"}
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={!isOnline || retrainMutation.isPending}
            onClick={() => retrainMutation.mutate()}
          >
            <RefreshCw
              className={`mr-1.5 size-3.5 ${retrainMutation.isPending ? "animate-spin" : ""}`}
            />
            {retrainMutation.isPending ? "Retraining…" : "Retrain on drift"}
          </Button>
          <Button
            size="sm"
            disabled={!isOnline || simulateMutation.isPending}
            onClick={() => {
              setDriftMode(true);
              simulateMutation.mutate(true);
            }}
          >
            <AlertTriangle className="mr-1.5 size-3.5" />
            {simulateMutation.isPending && driftMode ? "Simulating…" : "Test drift alert"}
          </Button>
        </div>
      }
    >
      {!isChecking && !isOnline ? <OfflineBanner onRetry={retryAll} /> : null}

      {isOnline && insightsQuery.data ? (
        <section className="rounded-lg border border-primary/30 bg-primary/5 p-4 text-xs">
          <div className="mb-1.5 flex items-center gap-2">
            <Sparkles className="size-4 text-primary" />
            <span className="font-semibold text-foreground">{insightsQuery.data.headline}</span>
          </div>
          <div className="flex flex-wrap gap-x-6 gap-y-1 text-muted-foreground">
            {insightsQuery.data.highlights.map((h) => (
              <span key={h}>• {h}</span>
            ))}
            {insightsQuery.data.warnings.map((w) => (
              <span key={w} className="text-chart-5">
                ⚠ {w}
              </span>
            ))}
          </div>
        </section>
      ) : null}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          icon={Activity}
          label="Total requests"
          value={monitoring.request_count.toLocaleString()}
          hint="logged"
        />
        <MetricCard
          icon={Gauge}
          label="Mean latency"
          value={`${monitoring.latency_ms.toFixed(1)} ms`}
          hint={
            monitoring.p95_latency_ms !== undefined
              ? `p50 ${monitoring.p50_latency_ms?.toFixed(1) ?? "0.0"} · p95 ${monitoring.p95_latency_ms.toFixed(1)} · p99 ${monitoring.p99_latency_ms?.toFixed(1) ?? "0.0"}`
              : "ms"
          }
        />
        <MetricCard
          icon={AlertTriangle}
          label="Error rate"
          value={`${errorRate}%`}
          hint={`${monitoring.error_count} errors`}
          tone={errorRate > 5 ? "destructive" : errorRate > 1 ? "warning" : "default"}
        />
        <MetricCard
          icon={Activity}
          label="Drift score"
          value={monitoring.drift_score.toFixed(3)}
          hint={
            monitoring.drift_status ?? (monitoring.drift_score >= warnThreshold ? "watch" : "low")
          }
          tone={driftTone}
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <section className="rounded-lg border border-border bg-card p-5">
          <h3 className="text-sm font-semibold">Request & latency trend</h3>
          <p className="mb-4 text-xs text-muted-foreground">
            Per-bucket inference volume and mean latency (ms)
          </p>
          <div className="h-[230px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={monitoring.series}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis
                  dataKey="label"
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
                <Area
                  type="monotone"
                  dataKey="requests"
                  stroke="var(--chart-1)"
                  fill="var(--chart-1)"
                  fillOpacity={0.18}
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="latency_ms"
                  stroke="var(--chart-2)"
                  fill="var(--chart-2)"
                  fillOpacity={0.1}
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-lg border border-border bg-card p-5">
          <h3 className="text-sm font-semibold">Prediction distribution</h3>
          <p className="mb-4 text-xs text-muted-foreground">
            Observed model output counts across recent traffic
          </p>
          <div className="h-[230px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={monitoring.prediction_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis
                  dataKey="label"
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
                <Bar dataKey="count" fill="var(--chart-2)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {monitoring.feature_drifts && monitoring.feature_drifts.length > 0 ? (
        <section className="rounded-lg border border-border bg-card p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold">Per-feature data drift indicators</h3>
              <p className="text-xs text-muted-foreground">
                Mean normalized shift compared to training baseline (warn ≥{" "}
                {warnThreshold.toFixed(2)})
              </p>
            </div>
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            {monitoring.feature_drifts.map((fd) => (
              <div
                key={fd.feature}
                className="rounded-md border border-border bg-background/40 p-3.5"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-medium">{fd.feature}</span>
                  <StatusBadge status={fd.status} />
                </div>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-muted">
                  <div
                    className={`h-full ${
                      fd.status === "high"
                        ? "bg-destructive"
                        : fd.status === "moderate"
                          ? "bg-chart-5"
                          : "bg-primary"
                    }`}
                    style={{ width: `${Math.min(100, fd.score * 100)}%` }}
                  />
                </div>
                <div className="mt-1.5 flex justify-between font-mono text-[10px] text-muted-foreground">
                  <span>score {fd.score.toFixed(3)}</span>
                  <span>
                    base {fd.baseline_mean ?? "—"} → live {fd.observed_mean ?? "—"}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      {monitoring.recent_logs && monitoring.recent_logs.length > 0 ? (
        <section className="overflow-hidden rounded-lg border border-border bg-card">
          <div className="border-b border-border px-5 py-4">
            <h3 className="text-sm font-semibold">Recent inference logs</h3>
          </div>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Time</TableHead>
                  <TableHead>Model</TableHead>
                  <TableHead>Output</TableHead>
                  <TableHead>Latency</TableHead>
                  <TableHead>Drift</TableHead>
                  <TableHead>Status</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {monitoring.recent_logs.map((log) => (
                  <TableRow key={log.id}>
                    <TableCell className="text-xs text-muted-foreground">
                      {formatDateTime(log.created_at)}
                    </TableCell>
                    <TableCell className="font-mono text-xs">{log.model_id}</TableCell>
                    <TableCell className="font-mono text-xs">
                      {log.error_message ? log.error_message : log.prediction_value}
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {log.latency_ms.toFixed(2)} ms
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {log.drift_score.toFixed(3)}
                    </TableCell>
                    <TableCell>
                      <StatusBadge status={log.status_code >= 400 ? "error" : "ok"} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </section>
      ) : null}
    </PageFrame>
  );
}
