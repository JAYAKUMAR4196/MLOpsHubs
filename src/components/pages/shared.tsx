import { useEffect, type ComponentType, type ReactNode } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertCircle, CloudOff, Database, RefreshCw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import {
  demoDatasets,
  demoDeployments,
  demoExperiments,
  demoModels,
  demoMonitoring,
} from "@/lib/demo-data";
import {
  apiSettingsChangedEvent,
  dataChangedEvent,
  getApiBaseUrl,
  mlopsApi,
  type TaskType,
} from "@/lib/mlops-api";

export function PageFrame({
  eyebrow,
  title,
  description,
  actions,
  children,
}: {
  eyebrow: string;
  title: string;
  description: string;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="space-y-6">
      <div className="card-elevated flex flex-col gap-4 rounded-xl border border-border bg-card px-6 py-5 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <span className="mb-2 inline-flex items-center rounded-full border border-primary/25 bg-accent px-2.5 py-0.5 font-mono text-[10px] font-semibold tracking-wider uppercase text-primary">
            {eyebrow}
          </span>
          <h2 className="text-2xl font-bold tracking-tight text-foreground sm:text-[28px]">
            {title}
          </h2>
          <p className="mt-1.5 max-w-2xl text-sm text-muted-foreground">{description}</p>
        </div>
        {actions ? (
          <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>
        ) : null}
      </div>
      {children}
    </div>
  );
}

export function MetricCard({
  icon: Icon,
  label,
  value,
  hint,
  tone = "default",
}: {
  icon: ComponentType<{ className?: string }>;
  label: string;
  value: string;
  hint?: string;
  tone?: "default" | "primary" | "warning" | "destructive";
}) {
  const valueTone =
    tone === "primary"
      ? "text-chart-2"
      : tone === "warning"
        ? "text-chart-5"
        : tone === "destructive"
          ? "text-destructive"
          : "text-foreground";
  const accentBar =
    tone === "primary"
      ? "from-chart-2/85 via-chart-2/20 to-transparent"
      : tone === "warning"
        ? "from-chart-5/85 via-chart-5/20 to-transparent"
        : tone === "destructive"
          ? "from-destructive/85 via-destructive/20 to-transparent"
          : "from-primary/85 via-primary/20 to-transparent";
  return (
    <div className="group card-elevated relative overflow-hidden rounded-xl border border-border/80 bg-card/85 p-5 backdrop-blur-sm transition-all duration-200 hover:border-primary/45">
      <div className={`absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r ${accentBar}`} />
      <div className="flex items-center justify-between gap-2">
        <div className="grid size-8 place-items-center rounded-lg border border-border bg-background/70 text-primary transition-colors group-hover:border-primary/40">
          <Icon className="size-4" />
        </div>
        {hint ? (
          <span className="truncate rounded-md border border-border/70 bg-background/60 px-2 py-0.5 font-mono text-[10px] uppercase text-muted-foreground">
            {hint}
          </span>
        ) : null}
      </div>
      <p className="mt-4 font-mono text-[10px] font-medium tracking-wider uppercase text-muted-foreground">
        {label}
      </p>
      <p className={`mt-1 font-mono text-2xl font-semibold tracking-tight ${valueTone}`}>{value}</p>
    </div>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const normalized = status.toLowerCase();
  let variantClass = "border-border bg-muted/70 text-muted-foreground";
  let dotClass = "bg-muted-foreground";
  if (["active", "production", "deployed", "completed", "ok", "low"].includes(normalized)) {
    variantClass = "border-chart-2/40 bg-chart-2/12 text-chart-2";
    dotClass = "bg-chart-2";
  } else if (["staging", "ready", "moderate"].includes(normalized)) {
    variantClass = "border-chart-5/40 bg-chart-5/12 text-chart-5";
    dotClass = "bg-chart-5";
  } else if (["high", "failed", "error", "inactive", "archived"].includes(normalized)) {
    variantClass = "border-destructive/40 bg-destructive/12 text-destructive";
    dotClass = "bg-destructive";
  }
  return (
    <Badge
      variant="outline"
      className={`gap-1.5 rounded-full px-2 py-0.5 font-mono text-[10px] font-medium uppercase ${variantClass}`}
    >
      <span className={`size-1.5 rounded-full ${dotClass}`} />
      {status}
    </Badge>
  );
}

export function TaskBadge({ task }: { task: TaskType }) {
  const label =
    task === "classification" ? "Classification" : task === "regression" ? "Regression" : "Anomaly";
  return (
    <Badge variant="outline" className="rounded-sm font-mono text-[10px] uppercase">
      {label}
    </Badge>
  );
}

export function OfflineBanner({ onRetry }: { onRetry?: () => void }) {
  return (
    <div
      role="status"
      className="flex flex-col gap-3 rounded-lg border border-chart-5/40 bg-chart-5/10 px-4 py-3 text-sm sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex items-start gap-3">
        <CloudOff className="mt-0.5 size-4 shrink-0 text-chart-5" />
        <div>
          <p className="font-medium text-foreground">
            ML service offline — showing read-only preview data
          </p>
          <p className="text-xs text-muted-foreground">
            Run{" "}
            <code className="rounded bg-background/60 px-1 py-0.5 font-mono text-[11px]">
              npm run dev:local
            </code>{" "}
            (no Docker needed) or start FastAPI at{" "}
            <code className="rounded bg-background/60 px-1 py-0.5 font-mono text-[11px]">
              {getApiBaseUrl()}
            </code>{" "}
            to upload datasets, train real scikit-learn models, and serve live predictions.
          </p>
        </div>
      </div>
      {onRetry ? (
        <Button size="sm" variant="outline" onClick={onRetry} className="shrink-0">
          <RefreshCw className="mr-1.5 size-3.5" />
          Retry
        </Button>
      ) : null}
    </div>
  );
}

export function EmptyState({
  icon: Icon = Database,
  title,
  description,
  action,
}: {
  icon?: ComponentType<{ className?: string }>;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-border bg-card/50 px-6 py-12 text-center">
      <Icon className="size-8 text-muted-foreground" />
      <h3 className="mt-3 text-sm font-semibold">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-muted-foreground">{description}</p>
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}

export function ErrorNotice({ message }: { message: string }) {
  return (
    <div
      role="alert"
      className="flex items-start gap-2.5 rounded-md border border-destructive/40 bg-destructive/10 px-3.5 py-2.5 text-xs text-destructive"
    >
      <AlertCircle className="mt-0.5 size-4 shrink-0" />
      <span>{message}</span>
    </div>
  );
}

export function LoadingPanel({ rows = 4 }: { rows?: number }) {
  return (
    <div className="space-y-3 rounded-lg border border-border bg-card p-5">
      {Array.from({ length: rows }).map((_, i) => (
        <Skeleton key={i} className="h-9 w-full" />
      ))}
    </div>
  );
}

export function formatMetric(metrics: Record<string, number | undefined>, task: TaskType): string {
  const accuracy = metrics["accuracy"];
  if (task === "classification" && accuracy !== undefined) {
    return `acc ${(accuracy * 100).toFixed(1)}%`;
  }
  const r2 = metrics["r2"];
  if (task === "regression" && r2 !== undefined) {
    return `R² ${r2.toFixed(3)}`;
  }
  const outlierRate = metrics["outlier_rate"];
  if (task === "anomaly_detection" && outlierRate !== undefined) {
    return `outliers ${(outlierRate * 100).toFixed(1)}%`;
  }
  const first = Object.entries(metrics).find(([, v]) => typeof v === "number");
  return first ? `${first[0]} ${Number(first[1]).toFixed(3)}` : "—";
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function useMlopsDataEvents() {
  const queryClient = useQueryClient();
  useEffect(() => {
    const invalidate = () => {
      void queryClient.invalidateQueries({ queryKey: ["mlops"] });
    };
    window.addEventListener(dataChangedEvent, invalidate);
    window.addEventListener(apiSettingsChangedEvent, invalidate);
    return () => {
      window.removeEventListener(dataChangedEvent, invalidate);
      window.removeEventListener(apiSettingsChangedEvent, invalidate);
    };
  }, [queryClient]);
}

export function useMlopsWorkspace() {
  useMlopsDataEvents();

  const health = useQuery({
    queryKey: ["mlops", "health"],
    queryFn: mlopsApi.health,
    retry: false,
    staleTime: 10000,
  });

  const isOnline = health.isSuccess;

  const datasetsQuery = useQuery({
    queryKey: ["mlops", "datasets"],
    queryFn: mlopsApi.datasets,
    enabled: isOnline,
    retry: false,
  });

  const modelsQuery = useQuery({
    queryKey: ["mlops", "models"],
    queryFn: mlopsApi.models,
    enabled: isOnline,
    retry: false,
  });

  const experimentsQuery = useQuery({
    queryKey: ["mlops", "experiments"],
    queryFn: mlopsApi.experiments,
    enabled: isOnline,
    retry: false,
  });

  const deploymentsQuery = useQuery({
    queryKey: ["mlops", "deployments"],
    queryFn: mlopsApi.deployments,
    enabled: isOnline,
    retry: false,
  });

  const monitoringQuery = useQuery({
    queryKey: ["mlops", "monitoring"],
    queryFn: mlopsApi.monitoring,
    enabled: isOnline,
    retry: false,
    refetchInterval: isOnline ? 30000 : false,
  });

  return {
    health,
    isOnline,
    isChecking: health.isLoading,
    datasets: isOnline ? (datasetsQuery.data ?? []) : demoDatasets,
    models: isOnline ? (modelsQuery.data ?? []) : demoModels,
    experiments: isOnline ? (experimentsQuery.data ?? []) : demoExperiments,
    deployments: isOnline ? (deploymentsQuery.data ?? []) : demoDeployments,
    monitoring: isOnline ? (monitoringQuery.data ?? demoMonitoring) : demoMonitoring,
    isDataLoading:
      isOnline &&
      (datasetsQuery.isLoading ||
        modelsQuery.isLoading ||
        experimentsQuery.isLoading ||
        deploymentsQuery.isLoading ||
        monitoringQuery.isLoading),
    retryAll: () => {
      void health.refetch();
      void datasetsQuery.refetch();
      void modelsQuery.refetch();
      void experimentsQuery.refetch();
      void deploymentsQuery.refetch();
      void monitoringQuery.refetch();
    },
  };
}
