import { useState, type FormEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { BarChart3, Database, FileSpreadsheet, Trash2, Upload } from "lucide-react";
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
import { mlopsApi, type DatasetRecord, type TaskType } from "@/lib/mlops-api";
import {
  EmptyState,
  ErrorNotice,
  LoadingPanel,
  OfflineBanner,
  PageFrame,
  TaskBadge,
  formatDateTime,
  useMlopsWorkspace,
} from "./shared";

export function DatasetsPage() {
  const { isOnline, isChecking, isDataLoading, datasets, retryAll } = useMlopsWorkspace();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [datasetName, setDatasetName] = useState("");
  const [task, setTask] = useState<TaskType>("classification");
  const [targetColumn, setTargetColumn] = useState("");
  const [formError, setFormError] = useState<string | null>(null);

  const uploadMutation = useMutation({
    mutationFn: () => {
      if (!file) throw new Error("Choose a CSV file first.");
      if (task !== "anomaly_detection" && !targetColumn.trim()) {
        throw new Error("Target column is required for classification and regression.");
      }
      return mlopsApi.uploadDataset(file, task, targetColumn, datasetName);
    },
    onSuccess: (created) => {
      toast.success(`Uploaded ${created.name} v${created.version} (${created.row_count} rows)`);
      setSelectedId(created.id);
      setFile(null);
      setDatasetName("");
      setTargetColumn("");
      setFormError(null);
    },
    onError: (err: Error) => {
      setFormError(err.message);
      toast.error(err.message);
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => mlopsApi.deleteDataset(id),
    onSuccess: (_res, deletedId) => {
      toast.success("Dataset deleted");
      if (selectedId === deletedId) setSelectedId(null);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    setFormError(null);
    if (!isOnline) {
      setFormError("Connect to the FastAPI ML service before uploading datasets.");
      return;
    }
    if (!file) {
      setFormError("Please select a .csv file to upload.");
      return;
    }
    uploadMutation.mutate();
  };

  const selectedDataset: DatasetRecord | undefined =
    datasets.find((d) => d.id === selectedId) ?? datasets[0];

  return (
    <PageFrame
      eyebrow="Data management"
      title="Datasets"
      description="Upload, validate, version, and profile CSV datasets for repeatable model training."
      actions={
        <Button asChild size="sm" variant="outline">
          <Link to="/experiments">Train a model</Link>
        </Button>
      }
    >
      {!isChecking && !isOnline ? <OfflineBanner onRetry={retryAll} /> : null}

      <section className="rounded-lg border border-border bg-card p-5">
        <div className="mb-4 flex items-center gap-2">
          <Upload className="size-4 text-primary" />
          <h3 className="text-sm font-semibold">Upload versioned CSV dataset</h3>
        </div>
        <form onSubmit={handleSubmit} className="grid gap-4 md:grid-cols-2 xl:grid-cols-5">
          <div className="space-y-1.5">
            <Label htmlFor="dataset-file" className="text-xs">
              CSV file
            </Label>
            <Input
              id="dataset-file"
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => {
                const picked = e.target.files?.[0] ?? null;
                setFile(picked);
                if (picked && !datasetName) {
                  setDatasetName(picked.name.replace(/\.csv$/i, ""));
                }
              }}
            />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="dataset-name" className="text-xs">
              Dataset name
            </Label>
            <Input
              id="dataset-name"
              placeholder="e.g. customer-churn"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
            />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="dataset-task" className="text-xs">
              ML task
            </Label>
            <Select value={task} onValueChange={(v) => setTask(v as TaskType)}>
              <SelectTrigger id="dataset-task">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="classification">Classification</SelectItem>
                <SelectItem value="regression">Regression</SelectItem>
                <SelectItem value="anomaly_detection">Anomaly detection</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="dataset-target" className="text-xs">
              Target column {task === "anomaly_detection" ? "(optional)" : "*"}
            </Label>
            <Input
              id="dataset-target"
              placeholder={task === "anomaly_detection" ? "None" : "e.g. species"}
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
            />
          </div>
          <div className="flex items-end">
            <Button
              type="submit"
              className="w-full"
              disabled={!isOnline || uploadMutation.isPending}
            >
              {uploadMutation.isPending ? "Validating & uploading…" : "Upload CSV"}
            </Button>
          </div>
        </form>
        {formError ? (
          <div className="mt-3">
            <ErrorNotice message={formError} />
          </div>
        ) : null}
      </section>

      {isDataLoading ? (
        <LoadingPanel rows={4} />
      ) : datasets.length === 0 ? (
        <EmptyState
          icon={Database}
          title="No datasets registered"
          description="Upload a CSV file above to validate columns, compute statistics, and create dataset v1."
        />
      ) : (
        <div className="grid gap-4 xl:grid-cols-3">
          <section className="overflow-hidden rounded-lg border border-border bg-card xl:col-span-2">
            <div className="border-b border-border px-5 py-4">
              <h3 className="text-sm font-semibold">Registered datasets ({datasets.length})</h3>
              <p className="text-xs text-muted-foreground">
                Select any row to inspect column statistics and sample records.
              </p>
            </div>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Dataset</TableHead>
                    <TableHead>Task</TableHead>
                    <TableHead>Rows</TableHead>
                    <TableHead>Target</TableHead>
                    <TableHead>Source</TableHead>
                    <TableHead>Created</TableHead>
                    <TableHead className="text-right">Action</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {datasets.map((ds) => {
                    const active = selectedDataset?.id === ds.id;
                    return (
                      <TableRow
                        key={ds.id}
                        onClick={() => setSelectedId(ds.id)}
                        className={`cursor-pointer ${active ? "bg-accent/50" : ""}`}
                      >
                        <TableCell>
                          <div className="flex items-center gap-2">
                            <FileSpreadsheet className="size-4 text-primary" />
                            <div>
                              <p className="font-medium">{ds.name}</p>
                              <p className="font-mono text-[10px] text-muted-foreground">
                                v{ds.version} · {ds.feature_names.length} features
                              </p>
                            </div>
                          </div>
                        </TableCell>
                        <TableCell>
                          <TaskBadge task={ds.task} />
                        </TableCell>
                        <TableCell className="font-mono text-xs">{ds.row_count}</TableCell>
                        <TableCell className="font-mono text-xs text-muted-foreground">
                          {ds.target_name ?? "—"}
                        </TableCell>
                        <TableCell className="text-xs capitalize text-muted-foreground">
                          {ds.source}
                        </TableCell>
                        <TableCell className="text-xs text-muted-foreground">
                          {formatDateTime(ds.created_at)}
                        </TableCell>
                        <TableCell className="text-right" onClick={(e) => e.stopPropagation()}>
                          <Button
                            type="button"
                            size="icon"
                            variant="ghost"
                            aria-label={`Delete ${ds.name} v${ds.version}`}
                            disabled={!isOnline || deleteMutation.isPending}
                            className="size-7 text-muted-foreground hover:text-destructive"
                            onClick={() => {
                              if (
                                window.confirm(
                                  `Delete dataset "${ds.name}" (v${ds.version})? Datasets referenced by trained models are protected.`,
                                )
                              ) {
                                deleteMutation.mutate(ds.id);
                              }
                            }}
                          >
                            <Trash2 className="size-3.5" />
                          </Button>
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </div>
          </section>

          <section className="space-y-4 rounded-lg border border-border bg-card p-5">
            {selectedDataset ? (
              <>
                <div className="flex items-center justify-between">
                  <div>
                    <p className="font-mono text-[10px] uppercase text-primary">
                      Dataset profile · v{selectedDataset.version}
                    </p>
                    <h3 className="text-base font-semibold">{selectedDataset.name}</h3>
                  </div>
                  <BarChart3 className="size-4 text-primary" />
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded-md border border-border bg-background/50 p-3">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Rows</p>
                    <p className="mt-1 font-mono text-lg">{selectedDataset.row_count}</p>
                  </div>
                  <div className="rounded-md border border-border bg-background/50 p-3">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Missing</p>
                    <p className="mt-1 font-mono text-lg">
                      {selectedDataset.stats?.total_missing ?? 0}
                    </p>
                  </div>
                </div>

                {selectedDataset.stats?.target_distribution &&
                selectedDataset.stats.target_distribution.length > 0 ? (
                  <div>
                    <p className="mb-2 font-mono text-[10px] uppercase text-muted-foreground">
                      Target distribution
                    </p>
                    <div className="h-[150px] w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={selectedDataset.stats.target_distribution}>
                          <CartesianGrid
                            strokeDasharray="3 3"
                            stroke="var(--border)"
                            vertical={false}
                          />
                          <XAxis
                            dataKey="label"
                            tick={{ fill: "var(--muted-foreground)", fontSize: 10 }}
                            axisLine={false}
                            tickLine={false}
                          />
                          <YAxis
                            tick={{ fill: "var(--muted-foreground)", fontSize: 10 }}
                            axisLine={false}
                            tickLine={false}
                            width={28}
                          />
                          <Tooltip
                            contentStyle={{
                              background: "var(--popover)",
                              borderColor: "var(--border)",
                              borderRadius: 6,
                              fontSize: 12,
                            }}
                          />
                          <Bar dataKey="count" fill="var(--chart-1)" radius={[3, 3, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                ) : null}

                <div>
                  <p className="mb-2 font-mono text-[10px] uppercase text-muted-foreground">
                    Feature schema & stats
                  </p>
                  <div className="max-h-[240px] space-y-2 overflow-y-auto pr-1">
                    {selectedDataset.stats?.columns
                      ? selectedDataset.stats.columns.map((col) => (
                          <div
                            key={col.name}
                            className="rounded-md border border-border bg-background/40 px-3 py-2 text-xs"
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-mono font-medium">{col.name}</span>
                              <span className="font-mono text-[10px] uppercase text-muted-foreground">
                                {col.dtype}
                              </span>
                            </div>
                            <p className="mt-1 font-mono text-[10px] text-muted-foreground">
                              {col.dtype === "numeric"
                                ? `mean ${col.mean ?? "—"} · std ${col.std ?? "—"} · min ${col.min ?? "—"} · max ${col.max ?? "—"}`
                                : `${col.unique_count} unique · missing ${col.missing_pct}%`}
                            </p>
                          </div>
                        ))
                      : selectedDataset.feature_names.map((feat) => (
                          <div
                            key={feat}
                            className="rounded-md border border-border bg-background/40 px-3 py-2 font-mono text-xs"
                          >
                            {feat}
                          </div>
                        ))}
                  </div>
                </div>
              </>
            ) : null}
          </section>
        </div>
      )}

      {selectedDataset?.sample_rows && selectedDataset.sample_rows.length > 0 ? (
        <section className="overflow-hidden rounded-lg border border-border bg-card">
          <div className="border-b border-border px-5 py-3.5">
            <h3 className="text-sm font-semibold">
              Sample rows preview — {selectedDataset.name} v{selectedDataset.version}
            </h3>
          </div>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  {Object.keys(selectedDataset.sample_rows[0]!).map((col) => (
                    <TableHead key={col} className="font-mono text-[11px]">
                      {col}
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {selectedDataset.sample_rows.map((row, idx) => (
                  <TableRow key={idx}>
                    {Object.entries(row).map(([k, v]) => (
                      <TableCell key={k} className="font-mono text-xs">
                        {v === null ? "null" : String(v)}
                      </TableCell>
                    ))}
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
