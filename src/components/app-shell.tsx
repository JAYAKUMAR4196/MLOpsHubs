import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Link, useLocation } from "@tanstack/react-router";
import {
  Activity,
  Boxes,
  Database,
  ExternalLink,
  FlaskConical,
  GitBranch,
  Layers3,
  Radio,
  Settings2,
  Workflow,
} from "lucide-react";
import { AppTour, AppTourButton, useAutoStartTour } from "@/components/app-tour";
import {
  apiSettingsChangedEvent,
  getApiBaseUrl,
  hydrateApiBaseUrl,
  mlopsApi,
} from "@/lib/mlops-api";

const navigation = [
  { label: "Pipeline", to: "/", icon: GitBranch },
  { label: "Datasets", to: "/datasets", icon: Database },
  { label: "Experiments", to: "/experiments", icon: FlaskConical },
  { label: "Models", to: "/models", icon: Boxes },
  { label: "Deployments", to: "/deployments", icon: Workflow },
  { label: "Monitoring", to: "/monitoring", icon: Activity },
  { label: "API", to: "/api", icon: Radio },
  { label: "Settings", to: "/settings", icon: Settings2 },
] as const;

export function AppShell({ children }: { children: ReactNode }) {
  const { pathname } = useLocation();
  const [serviceStatus, setServiceStatus] = useState<"checking" | "connected" | "offline">(
    "checking",
  );
  const [tourOpen, setTourOpen] = useState(false);

  useAutoStartTour(setTourOpen);

  const checkService = useCallback(async () => {
    try {
      await mlopsApi.health();
      setServiceStatus("connected");
    } catch {
      setServiceStatus("offline");
    }
  }, []);

  useEffect(() => {
    hydrateApiBaseUrl();
    void checkService();
    const interval = window.setInterval(checkService, 30000);
    const onSettings = () => void checkService();
    window.addEventListener(apiSettingsChangedEvent, onSettings);
    return () => {
      window.clearInterval(interval);
      window.removeEventListener(apiSettingsChangedEvent, onSettings);
    };
  }, [checkService]);

  const statusMeta =
    serviceStatus === "connected"
      ? {
          label: "Online",
          dot: "bg-chart-2",
          pill: "border-chart-2/35 bg-chart-2/10 text-chart-2",
        }
      : serviceStatus === "checking"
        ? {
            label: "Connecting",
            dot: "bg-chart-5",
            pill: "border-chart-5/35 bg-chart-5/10 text-chart-5",
          }
        : {
            label: "Preview mode",
            dot: "bg-muted-foreground",
            pill: "border-border bg-muted text-muted-foreground",
          };

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <header className="sticky top-0 z-30 border-b border-border bg-card/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
          <Link to="/" className="flex shrink-0 items-center gap-2.5">
            <div className="grid size-8 place-items-center rounded-lg bg-primary text-primary-foreground shadow-sm shadow-primary/30">
              <Layers3 className="size-4" />
            </div>
            <div className="leading-tight">
              <div className="text-sm font-bold tracking-tight text-foreground">MLOpsHub</div>
              <div className="font-mono text-[10px] tracking-wider uppercase text-muted-foreground">
                Pipeline Studio
              </div>
            </div>
          </Link>

          <nav
            aria-label="Workspace"
            className="hidden items-center gap-1 rounded-full border border-border bg-muted/60 p-1 lg:flex"
          >
            {navigation.map(({ label, to, icon: Icon }) => {
              const active = pathname === to;
              return (
                <Link
                  key={to}
                  to={to}
                  aria-current={active ? "page" : undefined}
                  className={`flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium transition-all ${
                    active
                      ? "bg-card text-primary shadow-sm ring-1 ring-border"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Icon className="size-3.5" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>

          <div className="flex shrink-0 items-center gap-2">
            <div
              className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[10px] font-semibold uppercase sm:flex ${statusMeta.pill}`}
            >
              <span className="relative flex size-1.5">
                {serviceStatus === "connected" ? (
                  <span className="absolute inline-flex size-full animate-ping rounded-full bg-chart-2 opacity-75" />
                ) : null}
                <span className={`relative inline-flex size-1.5 rounded-full ${statusMeta.dot}`} />
              </span>
              {statusMeta.label}
            </div>

            <AppTourButton onStart={() => setTourOpen(true)} />

            <a
              href={`${getApiBaseUrl()}/docs`}
              target="_blank"
              rel="noreferrer"
              className="hidden items-center gap-1 rounded-lg border border-border bg-card px-2.5 py-1.5 text-xs font-medium text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground sm:flex"
            >
              Docs
              <ExternalLink className="size-3" />
            </a>
          </div>
        </div>

        <nav
          aria-label="Workspace mobile"
          className="flex items-center gap-1 overflow-x-auto border-t border-border/70 bg-background/60 px-4 py-2 lg:hidden"
        >
          {navigation.map(({ label, to, icon: Icon }) => {
            const active = pathname === to;
            return (
              <Link
                key={to}
                to={to}
                aria-current={active ? "page" : undefined}
                className={`flex shrink-0 items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? "bg-primary text-primary-foreground"
                    : "text-muted-foreground hover:bg-muted hover:text-foreground"
                }`}
              >
                <Icon className="size-3.5" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>
      </header>

      <main className="bg-paper-dots flex-1">
        <div className="mx-auto w-full max-w-[1440px] px-4 py-8 sm:px-6 lg:px-8">{children}</div>
      </main>

      <footer className="border-t border-border bg-card">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 py-4 font-mono text-[10px] text-muted-foreground sm:px-6 lg:px-8">
          <span>MLOPSHUB PIPELINE STUDIO · SCIKIT-LEARN + FASTAPI</span>
          <span className="truncate">ENDPOINT · {getApiBaseUrl()}</span>
        </div>
      </footer>

      <AppTour open={tourOpen} onOpenChange={setTourOpen} />
    </div>
  );
}
