import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Check, Copy, Play } from "lucide-react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { getApiBaseUrl, mlopsApi } from "@/lib/mlops-api";
import { ErrorNotice, OfflineBanner, PageFrame, useMlopsWorkspace } from "./shared";

const endpoints = [
  { method: "GET", path: "/health", summary: "Service health, counts, and auth mode." },
  { method: "GET", path: "/datasets", summary: "List all versioned datasets and statistics." },
  { method: "POST", path: "/datasets", summary: "Upload and validate a CSV dataset (multipart)." },
  { method: "GET", path: "/experiments", summary: "List all tracked training runs and metrics." },
  { method: "POST", path: "/train", summary: "Train a scikit-learn pipeline and register model." },
  { method: "GET", path: "/models", summary: "List registered model versions and metadata." },
  {
    method: "PATCH",
    path: "/models/{model_id}/status",
    summary: "Promote or archive a model version.",
  },
  { method: "GET", path: "/deployments", summary: "List active and historical deployments." },
  { method: "POST", path: "/deployments", summary: "Deploy a model version to /predict." },
  { method: "POST", path: "/predict", summary: "Run real-time inference against active model." },
  {
    method: "GET",
    path: "/monitoring/summary",
    summary: "Aggregated traffic, latency, and drift.",
  },
];

export function ApiPage() {
  const { isOnline, isChecking, deployments, models, retryAll } = useMlopsWorkspace();
  const activeDep = deployments.find((d) => d.status === "active");
  const activeModel = models.find((m) => m.id === activeDep?.model_id) ?? models[0];
  const baseUrl = getApiBaseUrl();

  const defaultPayload = JSON.stringify(
    {
      model_id: activeModel?.id ?? null,
      features: activeModel?.feature_names.map(() => 1.5) ?? [5.1, 3.5, 1.4, 0.2],
    },
    null,
    2,
  );

  const [payloadText, setPayloadText] = useState(defaultPayload);
  const [responseText, setResponseText] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const curlSnippet = `curl -X POST ${baseUrl}/predict \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify({ features: activeModel?.feature_names.map(() => 1.5) ?? [5.1, 3.5, 1.4, 0.2] })}'`;

  const pythonSnippet = `import requests

response = requests.post(
    "${baseUrl}/predict",
    json={"features": ${JSON.stringify(activeModel?.feature_names.map(() => 1.5) ?? [5.1, 3.5, 1.4, 0.2])}},
    timeout=10,
)
print(response.json())`;

  const copyText = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      toast.success("Copied to clipboard");
      window.setTimeout(() => setCopiedKey(null), 1500);
    } catch {
      toast.error("Could not access clipboard");
    }
  };

  const runMutation = useMutation({
    mutationFn: () => {
      const parsed = JSON.parse(payloadText) as {
        model_id?: string | null;
        features: number[] | Record<string, number | string>;
      };
      return mlopsApi.predict(parsed.model_id ?? null, parsed.features);
    },
    onSuccess: (res) => {
      setResponseText(JSON.stringify(res, null, 2));
      setErrorMsg(null);
      toast.success("Inference request succeeded");
    },
    onError: (err: Error) => {
      setErrorMsg(err.message);
      setResponseText(null);
    },
  });

  return (
    <PageFrame
      eyebrow="Developer interface"
      title="API reference"
      description="Inspect FastAPI endpoints, copy client snippets, and execute live prediction calls."
    >
      {!isChecking && !isOnline ? <OfflineBanner onRetry={retryAll} /> : null}

      <div className="grid gap-4 xl:grid-cols-2">
        <section className="overflow-hidden rounded-lg border border-border bg-card">
          <div className="border-b border-border px-5 py-4">
            <h3 className="text-sm font-semibold">REST endpoints</h3>
            <p className="font-mono text-[11px] text-muted-foreground">Base URL: {baseUrl}</p>
          </div>
          <div className="divide-y divide-border">
            {endpoints.map((ep) => (
              <div
                key={`${ep.method}-${ep.path}`}
                className="flex items-start gap-3 px-5 py-3 text-xs"
              >
                <Badge
                  variant="outline"
                  className="mt-0.5 w-14 shrink-0 justify-center rounded-sm font-mono text-[10px]"
                >
                  {ep.method}
                </Badge>
                <div className="min-w-0 flex-1">
                  <p className="font-mono font-medium text-foreground">{ep.path}</p>
                  <p className="text-muted-foreground">{ep.summary}</p>
                </div>
              </div>
            ))}
          </div>
        </section>

        <div className="space-y-4">
          <section className="rounded-lg border border-border bg-card p-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold">Live POST /predict tester</h3>
              <Button
                size="sm"
                disabled={!isOnline || runMutation.isPending}
                onClick={() => runMutation.mutate()}
              >
                <Play className="mr-1.5 size-3.5" />
                {runMutation.isPending ? "Sending…" : "Send request"}
              </Button>
            </div>
            <Textarea
              className="font-mono text-xs"
              rows={7}
              value={payloadText}
              onChange={(e) => setPayloadText(e.target.value)}
            />
            {errorMsg ? (
              <div className="mt-3">
                <ErrorNotice message={errorMsg} />
              </div>
            ) : null}
            {responseText ? (
              <pre className="mt-3 max-h-[200px] overflow-auto rounded-md border border-primary/40 bg-background p-3 font-mono text-[11px] text-primary">
                {responseText}
              </pre>
            ) : null}
          </section>

          <section className="space-y-3 rounded-lg border border-border bg-card p-5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">cURL snippet</h3>
              <Button size="sm" variant="ghost" onClick={() => void copyText("curl", curlSnippet)}>
                {copiedKey === "curl" ? (
                  <Check className="size-3.5" />
                ) : (
                  <Copy className="size-3.5" />
                )}
              </Button>
            </div>
            <pre className="overflow-x-auto rounded-md border border-border bg-background p-3 font-mono text-[11px] text-muted-foreground">
              {curlSnippet}
            </pre>

            <div className="flex items-center justify-between pt-2">
              <h3 className="text-sm font-semibold">Python snippet</h3>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => void copyText("python", pythonSnippet)}
              >
                {copiedKey === "python" ? (
                  <Check className="size-3.5" />
                ) : (
                  <Copy className="size-3.5" />
                )}
              </Button>
            </div>
            <pre className="overflow-x-auto rounded-md border border-border bg-background p-3 font-mono text-[11px] text-muted-foreground">
              {pythonSnippet}
            </pre>
          </section>
        </div>
      </div>
    </PageFrame>
  );
}
