export type TaskType = "classification" | "regression" | "anomaly_detection";
export type DriftLevel = "low" | "moderate" | "high";
export type ModelLifecycleStatus = "staging" | "production" | "archived" | "ready" | "deployed";
export type DeploymentStatus = "active" | "inactive";

export interface ServiceHealth {
  status: string;
  datasets: number;
  models: number;
  active_deployments?: number;
  request_count?: number;
  api_key_required?: boolean;
}

export interface ColumnProfile {
  name: string;
  dtype: "numeric" | "categorical";
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  mean?: number | null;
  std?: number | null;
  min?: number | null;
  q25?: number | null;
  median?: number | null;
  q75?: number | null;
  max?: number | null;
  top_values?: Array<{ label: string; count: number }> | null;
}

export interface DatasetStats {
  row_count: number;
  column_count: number;
  numeric_columns: number;
  categorical_columns: number;
  total_missing: number;
  columns: ColumnProfile[];
  target_distribution: Array<{ label: string; count: number }>;
}

export interface DatasetRecord {
  id: string;
  name: string;
  task: TaskType;
  version: number;
  row_count: number;
  column_count?: number;
  feature_names: string[];
  target_name: string | null;
  created_at: string;
  source: string;
  checksum_sha256?: string | null;
  stats?: DatasetStats | null;
  sample_rows?: Array<Record<string, string | number | null>>;
}

export interface ModelMetrics {
  accuracy?: number;
  f1_weighted?: number;
  precision_weighted?: number;
  recall_weighted?: number;
  r2?: number;
  rmse?: number;
  mae?: number;
  outlier_rate?: number;
  mean_decision_score?: number;
  std_decision_score?: number;
  [key: string]: number | undefined;
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
}

export interface ModelRecord {
  id: string;
  model_name: string;
  dataset_id: string;
  dataset_name: string;
  dataset_version: number;
  version: number;
  task: TaskType;
  algorithm: string;
  hyperparameters?: Record<string, number | string | boolean>;
  metrics: ModelMetrics;
  feature_importances?: FeatureImportanceItem[];
  status: string;
  created_at: string;
  feature_names: string[];
  baseline_stats?: Record<
    string,
    {
      dtype: "numeric" | "categorical";
      mean?: number;
      std?: number;
      min?: number;
      max?: number;
      median?: number;
      frequencies?: Record<string, number>;
    }
  >;
}

export interface TrainRequestPayload {
  dataset_id: string;
  model_name: string;
  task: TaskType;
  algorithm?: string;
  hyperparameters?: Record<string, number | string | boolean>;
  test_size?: number;
  random_state?: number;
}

export interface ExperimentRecord {
  id: string;
  model_id: string | null;
  model_name: string;
  model_version: number;
  dataset_id?: string;
  dataset_name: string;
  dataset_version: number;
  task: TaskType;
  algorithm?: string;
  parameters: Record<string, number | string | boolean>;
  metrics: ModelMetrics;
  duration_ms: number;
  status?: string;
  error_message?: string | null;
  created_at: string;
}

export interface DeploymentRecord {
  id: string;
  model_id: string;
  model_name: string;
  model_version: number;
  task?: TaskType | null;
  algorithm?: string | null;
  feature_names?: string[];
  status: DeploymentStatus;
  endpoint: string;
  created_at?: string | null;
  updated_at: string;
}

export interface FeatureDriftItem {
  feature: string;
  score: number;
  status: DriftLevel;
  baseline_mean?: number | null;
  observed_mean?: number | null;
}

export interface MetricPoint {
  label: string;
  requests: number;
  latency_ms: number;
  errors?: number;
}

export interface PredictionLabel {
  label: string;
  count: number;
}

export interface PredictionLogEntry {
  id: number;
  model_id: string;
  prediction_value: string;
  latency_ms: number;
  drift_score: number;
  status_code: number;
  error_message?: string | null;
  created_at: string;
}

export interface MonitoringSummary {
  request_count: number;
  error_count: number;
  error_rate?: number;
  latency_ms: number;
  p50_latency_ms?: number;
  p95_latency_ms?: number;
  p99_latency_ms?: number;
  drift_score: number;
  drift_status?: DriftLevel;
  prediction_distribution: PredictionLabel[];
  series: MetricPoint[];
  feature_drifts?: FeatureDriftItem[];
  recent_logs?: PredictionLogEntry[];
}

export interface DatasetRecommendation {
  severity: "info" | "warning" | "high";
  category: string;
  message: string;
  action: string;
}

export interface DatasetAnalysis {
  dataset_id: string;
  dataset_name: string;
  version: number;
  quality_score: number;
  duplicate_rows: number;
  total_missing: number;
  empty_columns: string[];
  recommendations: DatasetRecommendation[];
}

export interface AutoMLCandidate {
  model_id: string;
  model_name: string;
  version: number;
  algorithm: string;
  metrics: ModelMetrics;
  score: number;
  duration_ms: number;
}

export interface AutoMLResult {
  dataset_id: string;
  task: TaskType;
  best_model_id: string;
  best_algorithm: string;
  best_score: number;
  leaderboard: AutoMLCandidate[];
}

export interface ABPredictResponse {
  model_a: PredictionResult;
  model_b: PredictionResult;
  agreement: boolean;
}

export interface ActivityLogEntry {
  id: number;
  action: string;
  resource_type: string;
  resource_id: string;
  details: Record<string, unknown>;
  created_at: string;
}

export interface SystemInfo {
  python_version: string;
  platform: string;
  cpu_count: number;
  gpu_available: boolean;
  db_size_kb: number;
  sklearn_version: string;
  pandas_version: string;
  numpy_version: string;
  api_key_required: boolean;
  cors_mode: string;
}

export interface InsightsSummary {
  headline: string;
  highlights: string[];
  warnings: string[];
  next_actions: string[];
  source: string;
}

export interface PredictionResult {
  prediction: string | number;
  model_id: string;
  model_name?: string;
  model_version?: number;
  latency_ms: number;
  drift_score: number;
  drift_status?: DriftLevel;
  probabilities?: Record<string, number> | null;
  anomaly_score?: number | null;
  feature_drift?: FeatureDriftItem[];
}

export const ALGORITHM_OPTIONS: Record<TaskType, Array<{ value: string; label: string }>> = {
  classification: [
    { value: "random_forest", label: "Random Forest Classifier" },
    { value: "logistic_regression", label: "Logistic Regression" },
    { value: "decision_tree", label: "Decision Tree Classifier" },
    { value: "svm", label: "Support Vector Machine (SVC)" },
    { value: "gradient_boosting", label: "Gradient Boosting Classifier" },
  ],
  regression: [
    { value: "random_forest", label: "Random Forest Regressor" },
    { value: "linear_regression", label: "Linear Regression" },
    { value: "decision_tree", label: "Decision Tree Regressor" },
    { value: "ridge", label: "Ridge Regression" },
    { value: "gradient_boosting", label: "Gradient Boosting Regressor" },
  ],
  anomaly_detection: [
    { value: "isolation_forest", label: "Isolation Forest" },
    { value: "local_outlier_factor", label: "Local Outlier Factor" },
    { value: "one_class_svm", label: "One-Class SVM" },
  ],
};

const configuredBaseUrl = import.meta.env["VITE_MLOPS_API_URL"]?.trim();
export const DEFAULT_API_BASE_URL = (configuredBaseUrl || "http://127.0.0.1:8000").replace(
  /\/$/,
  "",
);
let baseUrl = DEFAULT_API_BASE_URL;
let sessionApiKey = "";
let driftWarnThreshold = 0.25;

export const apiSettingsChangedEvent = "mlopshub:api-settings-changed";
export const dataChangedEvent = "mlopshub:data-changed";

export function getApiBaseUrl() {
  return baseUrl;
}

export function hydrateApiBaseUrl() {
  if (typeof window === "undefined") return baseUrl;
  const saved = window.localStorage.getItem("mlopshub-api-url");
  if (saved) {
    baseUrl = saved.replace(/\/$/, "");
    // Prefer IPv4 loopback when upgrading saved default localhost URLs (avoids paused IPv6 Docker proxy hangs on macOS).
    if (baseUrl === "http://localhost:8000") {
      baseUrl = "http://127.0.0.1:8000";
    }
  }
  const savedThreshold = window.localStorage.getItem("mlopshub-drift-threshold");
  if (savedThreshold) {
    const parsed = Number.parseFloat(savedThreshold);
    if (!Number.isNaN(parsed) && parsed > 0 && parsed < 1) {
      driftWarnThreshold = parsed;
    }
  }
  return baseUrl;
}

export function setApiBaseUrl(value: string) {
  baseUrl = value.trim().replace(/\/$/, "") || DEFAULT_API_BASE_URL;
  if (typeof window !== "undefined") {
    window.localStorage.setItem("mlopshub-api-url", baseUrl);
    window.dispatchEvent(new Event(apiSettingsChangedEvent));
  }
}

export function resetApiBaseUrl() {
  setApiBaseUrl(DEFAULT_API_BASE_URL);
}

// Keep API key in memory only so secrets are never written to localStorage.
export function getApiKey() {
  return sessionApiKey;
}

export function setApiKey(value: string) {
  sessionApiKey = value.trim();
  if (typeof window !== "undefined") {
    window.dispatchEvent(new Event(apiSettingsChangedEvent));
  }
}

export function getDriftWarnThreshold() {
  return driftWarnThreshold;
}

export function setDriftWarnThreshold(value: number) {
  driftWarnThreshold = Math.min(0.95, Math.max(0.05, value));
  if (typeof window !== "undefined") {
    window.localStorage.setItem("mlopshub-drift-threshold", String(driftWarnThreshold));
    window.dispatchEvent(new Event(apiSettingsChangedEvent));
  }
}

function notifyDataChanged() {
  if (typeof window !== "undefined") window.dispatchEvent(new Event(dataChangedEvent));
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  const headers: Record<string, string> = {};
  if (init?.body !== undefined && !(init?.body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
  }
  if (sessionApiKey) {
    headers["X-API-Key"] = sessionApiKey;
  }
  try {
    response = await fetch(`${getApiBaseUrl()}${path}`, {
      ...init,
      headers: {
        ...headers,
        ...(init?.headers as Record<string, string> | undefined),
      },
      signal: init?.signal ?? AbortSignal.timeout(15000),
    });
  } catch {
    throw new Error(`The ML service could not be reached at ${getApiBaseUrl()}.`);
  }

  if (!response.ok) {
    let message = `The ML service returned ${response.status}.`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) message = body.detail;
    } catch {
      // Keep the status message if the service did not return JSON.
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export const mlopsApi = {
  health: () => request<ServiceHealth>("/health"),
  datasets: () => request<DatasetRecord[]>("/datasets"),
  datasetDetail: (datasetId: string) => request<DatasetRecord>(`/datasets/${datasetId}`),
  uploadDataset: async (file: File, task: TaskType, target: string, customName?: string) => {
    const form = new FormData();
    form.set("file", file);
    form.set("name", (customName || file.name.replace(/\.csv$/i, "")).trim());
    form.set("task", task);
    if (target.trim()) form.set("target_column", target.trim());
    const dataset = await request<DatasetRecord>("/datasets", { method: "POST", body: form });
    notifyDataChanged();
    return dataset;
  },
  experiments: () => request<ExperimentRecord[]>("/experiments"),
  train: async (
    payloadOrDatasetId: TrainRequestPayload | string,
    modelName?: string,
    task?: TaskType,
  ) => {
    const body: TrainRequestPayload =
      typeof payloadOrDatasetId === "string"
        ? {
            dataset_id: payloadOrDatasetId,
            model_name: modelName ?? "model",
            task: task ?? "classification",
          }
        : payloadOrDatasetId;
    const model = await request<ModelRecord>("/train", {
      method: "POST",
      body: JSON.stringify(body),
    });
    notifyDataChanged();
    return model;
  },
  models: () => request<ModelRecord[]>("/models"),
  updateModelStatus: async (modelId: string, status: "staging" | "production" | "archived") => {
    const updated = await request<ModelRecord>(`/models/${modelId}/status`, {
      method: "PATCH",
      body: JSON.stringify({ status }),
    });
    notifyDataChanged();
    return updated;
  },
  deployments: () => request<DeploymentRecord[]>("/deployments"),
  deploy: async (modelId: string, endpoint = "/predict") => {
    const deployment = await request<DeploymentRecord>("/deployments", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, endpoint }),
    });
    notifyDataChanged();
    return deployment;
  },
  updateDeploymentStatus: async (deploymentId: string, status: DeploymentStatus) => {
    const updated = await request<DeploymentRecord>(`/deployments/${deploymentId}`, {
      method: "PATCH",
      body: JSON.stringify({ status }),
    });
    notifyDataChanged();
    return updated;
  },
  monitoring: () => request<MonitoringSummary>("/monitoring/summary"),
  predict: async (modelId: string | null, features: number[] | Record<string, number | string>) => {
    const result = await request<PredictionResult>("/predict", {
      method: "POST",
      body: JSON.stringify({ ...(modelId ? { model_id: modelId } : {}), features }),
    });
    notifyDataChanged();
    return result;
  },
  simulateTraffic: async (modelId: string | null, count: number, driftMultiplier: number) => {
    const result = await request<PredictionResult[]>("/monitoring/simulate", {
      method: "POST",
      body: JSON.stringify({
        ...(modelId ? { model_id: modelId } : {}),
        count,
        drift_multiplier: driftMultiplier,
      }),
    });
    notifyDataChanged();
    return result;
  },
  analyzeDataset: (datasetId: string) =>
    request<DatasetAnalysis>(`/datasets/${datasetId}/analysis`),
  deleteDataset: async (datasetId: string) => {
    const result = await request<{ deleted: boolean; id: string }>(`/datasets/${datasetId}`, {
      method: "DELETE",
    });
    notifyDataChanged();
    return result;
  },
  runAutoML: async (payload: {
    dataset_id: string;
    model_prefix: string;
    task: TaskType;
    test_size?: number;
  }) => {
    const result = await request<AutoMLResult>("/automl", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    notifyDataChanged();
    return result;
  },
  deleteModel: async (modelId: string) => {
    const result = await request<{ deleted: boolean; id: string }>(`/models/${modelId}`, {
      method: "DELETE",
    });
    notifyDataChanged();
    return result;
  },
  rollbackDeployment: async (deploymentId: string) => {
    const result = await request<DeploymentRecord>(`/deployments/${deploymentId}/rollback`, {
      method: "POST",
    });
    notifyDataChanged();
    return result;
  },
  predictAB: async (
    modelAId: string,
    modelBId: string,
    features: number[] | Record<string, number | string>,
  ) => {
    const result = await request<ABPredictResponse>("/predict/ab", {
      method: "POST",
      body: JSON.stringify({ model_a_id: modelAId, model_b_id: modelBId, features }),
    });
    notifyDataChanged();
    return result;
  },
  retrainOnDrift: async (modelId: string | null, force = false) => {
    const result = await request<ModelRecord>("/monitoring/retrain-on-drift", {
      method: "POST",
      body: JSON.stringify({ ...(modelId ? { model_id: modelId } : {}), force }),
    });
    notifyDataChanged();
    return result;
  },
  insights: () => request<InsightsSummary>("/insights"),
  activity: () => request<ActivityLogEntry[]>("/activity"),
  systemInfo: () => request<SystemInfo>("/system/info"),
  resetWorkspace: async (reseed = false) => {
    const result = await request<{
      cleared: boolean;
      reseeded: boolean;
      datasets: number;
      models: number;
    }>(`/system/reset?reseed=${reseed ? "true" : "false"}`, {
      method: "POST",
    });
    notifyDataChanged();
    return result;
  },
};
