import { beforeEach, describe, expect, it, vi } from "vitest";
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

function installMemoryLocalStorage() {
  const store = new Map<string, string>();
  const mockStorage: Storage = {
    get length() {
      return store.size;
    },
    clear: () => store.clear(),
    getItem: (key) => store.get(key) ?? null,
    key: (index) => Array.from(store.keys())[index] ?? null,
    removeItem: (key) => {
      store.delete(key);
    },
    setItem: (key, value) => {
      store.set(key, String(value));
    },
  };
  Object.defineProperty(window, "localStorage", { value: mockStorage, configurable: true });
}

describe("mlopsApi client", () => {
  beforeEach(() => {
    installMemoryLocalStorage();
    window.localStorage.clear();
    resetApiBaseUrl();
    setApiKey("");
    setDriftWarnThreshold(0.25);
    vi.restoreAllMocks();
  });

  it("persists base URL and drift threshold while keeping API key in memory only", () => {
    setApiBaseUrl("http://ml.example.local:9000/");
    setDriftWarnThreshold(0.4);
    setApiKey("memory-only-secret");

    expect(getApiBaseUrl()).toBe("http://ml.example.local:9000");
    expect(getDriftWarnThreshold()).toBe(0.4);
    expect(getApiKey()).toBe("memory-only-secret");
    expect(window.localStorage.getItem("mlopshub-api-url")).toBe("http://ml.example.local:9000");
    expect(window.localStorage.getItem("mlopshub-api-key")).toBeNull();

    resetApiBaseUrl();
    expect(getApiBaseUrl()).toBe(DEFAULT_API_BASE_URL);
  });

  it("attaches X-API-Key header and parses structured backend errors", async () => {
    setApiKey("test-key-123");
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Dataset not found." }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(mlopsApi.datasetDetail("missing")).rejects.toThrow("Dataset not found.");
    const callInit = fetchMock.mock.calls[0]?.[1];
    expect((callInit?.headers as Record<string, string>)["X-API-Key"]).toBe("test-key-123");
  });

  it("sends structured training requests to POST /train", async () => {
    const mockModel = {
      id: "iris-v2",
      model_name: "iris-rf",
      dataset_id: "iris-v1",
      dataset_name: "iris-species",
      dataset_version: 1,
      version: 2,
      task: "classification",
      algorithm: "RandomForestClassifier",
      metrics: { accuracy: 0.967 },
      status: "staging",
      created_at: "2026-12-24T00:00:00Z",
      feature_names: ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(mockModel), {
        status: 201,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const result = await mlopsApi.train({
      dataset_id: "iris-v1",
      model_name: "iris-rf",
      task: "classification",
      algorithm: "random_forest",
      test_size: 0.25,
    });

    expect(result.version).toBe(2);
    expect(fetchMock).toHaveBeenCalledWith(
      `${DEFAULT_API_BASE_URL}/train`,
      expect.objectContaining({ method: "POST" }),
    );
  });
});
