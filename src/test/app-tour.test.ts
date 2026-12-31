import { describe, expect, it } from "vitest";
import { TOUR_STEPS, TOUR_STORAGE_KEY } from "@/components/app-tour";

describe("App tour steps", () => {
  it("covers all 8 workspace lifecycle routes in order", () => {
    expect(TOUR_STEPS).toHaveLength(8);
    expect(TOUR_STEPS.map((s) => s.route)).toEqual([
      "/",
      "/datasets",
      "/experiments",
      "/models",
      "/deployments",
      "/monitoring",
      "/api",
      "/settings",
    ]);
    expect(TOUR_STORAGE_KEY).toBe("mlopshub-tour-completed");
  });

  it("provides non-empty titles, descriptions, and tips for every step", () => {
    for (const step of TOUR_STEPS) {
      expect(step.title.length).toBeGreaterThan(3);
      expect(step.description.length).toBeGreaterThan(10);
      expect(step.tip.length).toBeGreaterThan(5);
    }
  });
});
