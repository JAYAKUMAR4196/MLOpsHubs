import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "@tanstack/react-router";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Boxes,
  Compass,
  Database,
  FlaskConical,
  Gauge,
  Radio,
  Settings2,
  Workflow,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

export const TOUR_STORAGE_KEY = "mlopshub-tour-completed";
export const START_TOUR_EVENT = "mlopshub:start-tour";

export interface TourStep {
  id: string;
  stage: string;
  title: string;
  route:
    | "/"
    | "/datasets"
    | "/experiments"
    | "/models"
    | "/deployments"
    | "/monitoring"
    | "/api"
    | "/settings";
  description: string;
  tip: string;
  icon: typeof Gauge;
}

export const TOUR_STEPS: TourStep[] = [
  {
    id: "overview",
    stage: "01 · Pipeline Studio",
    title: "Interactive 6-stage ML workflow",
    route: "/",
    description:
      "Navigate your entire ML lifecycle visually — click Data, Train, Evaluate, Register, Deploy, or Monitor to inspect live state and run actions inline.",
    tip: "Click Deploy or Run AutoML right inside the Pipeline Studio canvas.",
    icon: Gauge,
  },
  {
    id: "datasets",
    stage: "02 · Data",
    title: "Upload, validate & version datasets",
    route: "/datasets",
    description:
      "Ingest CSV files with automatic incremental versioning (v1, v2, ...), schema profiling, target distribution charts, and up to 100-row previews.",
    tip: "Three built-in datasets (Iris, Diabetes, Sensor Anomalies) are already seeded.",
    icon: Database,
  },
  {
    id: "experiments",
    stage: "03 · Training",
    title: "Train models & run AutoML",
    route: "/experiments",
    description:
      "Launch real scikit-learn training for classification, regression, or anomaly detection. Compare metrics, durations, and run one-click AutoML across all algorithms.",
    tip: "Try clicking AutoML to benchmark every supported estimator on Iris automatically.",
    icon: FlaskConical,
  },
  {
    id: "models",
    stage: "04 · Registry",
    title: "Version & promote registered models",
    route: "/models",
    description:
      "Inspect evaluation metrics, feature importance bars, and input schemas. Move models between staging, production, and archived states.",
    tip: "Click Deploy on any version to promote it directly to /predict.",
    icon: Boxes,
  },
  {
    id: "deployments",
    stage: "05 · Serving",
    title: "Manage endpoints & test live predictions",
    route: "/deployments",
    description:
      "Activate or deactivate serving endpoints, promote new versions, and send real-time inference requests with the dynamically generated feature form.",
    tip: "The Prediction Tester pre-fills baseline mean values from training data.",
    icon: Workflow,
  },
  {
    id: "monitoring",
    stage: "06 · Observability",
    title: "Monitor latency, errors & data drift",
    route: "/monitoring",
    description:
      "Observe request trends, P50/P95/P99 latency, error rates, prediction distribution, per-feature drift bars, and live deterministic analytics insights.",
    tip: "Use Test drift alert to send shifted traffic, then trigger Retrain on drift.",
    icon: Activity,
  },
  {
    id: "api",
    stage: "07 · Developer API",
    title: "Explore REST endpoints & playground",
    route: "/api",
    description:
      "Browse every FastAPI route, copy ready-to-run cURL or Python snippets, and send custom JSON payloads to POST /predict.",
    tip: "Full interactive OpenAPI docs are also available at http://localhost:8000/docs.",
    icon: Radio,
  },
  {
    id: "settings",
    stage: "08 · Configuration",
    title: "Connection, security & diagnostics",
    route: "/settings",
    description:
      "Configure the ML service base URL, optional in-memory X-API-Key, drift warning threshold, and inspect runtime CPU/GPU/SQLite diagnostics and activity logs.",
    tip: "You can replay this tour anytime using the Tour button in the top bar.",
    icon: Settings2,
  },
];

function readTourCompleted(): boolean {
  try {
    if (typeof window === "undefined" || !window.localStorage) return false;
    return window.localStorage.getItem(TOUR_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

function writeTourCompleted(completed: boolean): void {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    if (completed) {
      window.localStorage.setItem(TOUR_STORAGE_KEY, "true");
    } else {
      window.localStorage.removeItem(TOUR_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors in restricted environments
  }
}

export function AppTourButton({ onStart }: { onStart: () => void }) {
  return (
    <Button
      type="button"
      size="sm"
      variant="outline"
      onClick={onStart}
      className="h-8 gap-1.5 px-2.5 text-xs"
    >
      <Compass className="size-3.5 text-primary" />
      <span className="hidden sm:inline">App Tour</span>
    </Button>
  );
}

export function AppTour({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (v: boolean) => void;
}) {
  const navigate = useNavigate();
  const [stepIndex, setStepIndex] = useState(0);

  const step = TOUR_STEPS[stepIndex]!;
  const isFirst = stepIndex === 0;
  const isLast = stepIndex === TOUR_STEPS.length - 1;
  const progressPct = ((stepIndex + 1) / TOUR_STEPS.length) * 100;
  const Icon = step.icon;

  const goToStep = useCallback(
    (nextIndex: number) => {
      const clamped = Math.max(0, Math.min(TOUR_STEPS.length - 1, nextIndex));
      setStepIndex(clamped);
      const target = TOUR_STEPS[clamped];
      if (target) {
        void navigate({ to: target.route });
      }
    },
    [navigate],
  );

  const closeTour = useCallback(
    (markComplete: boolean) => {
      if (markComplete) writeTourCompleted(true);
      onOpenChange(false);
    },
    [onOpenChange],
  );

  useEffect(() => {
    if (open) {
      setStepIndex(0);
      void navigate({ to: TOUR_STEPS[0]!.route });
    }
  }, [open, navigate]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        closeTour(true);
      } else if (event.key === "ArrowRight") {
        if (isLast) closeTour(true);
        else goToStep(stepIndex + 1);
      } else if (event.key === "ArrowLeft" && !isFirst) {
        goToStep(stepIndex - 1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, stepIndex, isFirst, isLast, goToStep, closeTour]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="false"
      aria-label="MLOpsHub App Tour"
      className="fixed right-4 bottom-4 left-4 z-50 mx-auto max-w-md rounded-2xl border border-primary/35 bg-card p-5 shadow-xl shadow-slate-900/10 sm:right-6 sm:bottom-6 sm:left-auto sm:mx-0 sm:w-[410px]"
    >
      <div className="mb-3 flex items-start justify-between gap-3">
        <div className="flex items-center gap-2">
          <div className="grid size-8 shrink-0 place-items-center rounded-md bg-primary/15 text-primary">
            <Icon className="size-4" />
          </div>
          <div>
            <Badge
              variant="outline"
              className="rounded-sm border-primary/40 bg-primary/10 font-mono text-[10px] uppercase text-primary"
            >
              {step.stage}
            </Badge>
            <p className="mt-0.5 font-mono text-[10px] text-muted-foreground">
              Step {stepIndex + 1} of {TOUR_STEPS.length}
            </p>
          </div>
        </div>
        <Button
          type="button"
          size="icon"
          variant="ghost"
          aria-label="Close app tour"
          onClick={() => closeTour(true)}
          className="size-7 text-muted-foreground hover:text-foreground"
        >
          <X className="size-4" />
        </Button>
      </div>

      <div className="mb-4 h-1 w-full overflow-hidden rounded-full bg-muted">
        <div
          className="h-full bg-primary transition-all duration-300"
          style={{ width: `${progressPct}%` }}
        />
      </div>

      <h3 className="text-base font-semibold text-foreground">{step.title}</h3>
      <p className="mt-1.5 text-sm leading-relaxed text-muted-foreground">{step.description}</p>

      <div className="mt-3 rounded-md border border-border bg-background/60 px-3 py-2 text-xs text-muted-foreground">
        <span className="font-mono text-[10px] font-semibold uppercase text-primary">Tip: </span>
        {step.tip}
      </div>

      <div className="mt-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1">
          {TOUR_STEPS.map((s, idx) => (
            <button
              key={s.id}
              type="button"
              aria-label={`Go to step ${idx + 1}: ${s.title}`}
              onClick={() => goToStep(idx)}
              className={`h-1.5 rounded-full transition-all ${
                idx === stepIndex
                  ? "w-5 bg-primary"
                  : "w-1.5 bg-muted-foreground/40 hover:bg-muted-foreground"
              }`}
            />
          ))}
        </div>

        <div className="flex items-center gap-2">
          {!isFirst ? (
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => goToStep(stepIndex - 1)}
            >
              <ArrowLeft className="mr-1 size-3.5" />
              Back
            </Button>
          ) : (
            <Button type="button" size="sm" variant="ghost" onClick={() => closeTour(true)}>
              Skip
            </Button>
          )}
          <Button
            type="button"
            size="sm"
            onClick={() => (isLast ? closeTour(true) : goToStep(stepIndex + 1))}
          >
            {isLast ? "Finish" : "Next"}
            {!isLast ? <ArrowRight className="ml-1 size-3.5" /> : null}
          </Button>
        </div>
      </div>
    </div>
  );
}

export function useAutoStartTour(setOpen: (v: boolean) => void) {
  useEffect(() => {
    const onStartEvent = () => setOpen(true);
    window.addEventListener(START_TOUR_EVENT, onStartEvent);
    let timer: number | undefined;
    if (!readTourCompleted()) {
      timer = window.setTimeout(() => setOpen(true), 600);
    }
    return () => {
      window.removeEventListener(START_TOUR_EVENT, onStartEvent);
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [setOpen]);
}
