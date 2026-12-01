import { describe, expect, it } from "vitest";
import type { EditablePlan } from "@/types";
import { countPlan, isCommittable, removeNode, renameNode } from "./editPlan";

const base = (): EditablePlan => ({
  phases: [
    {
      title: "P1",
      modules: [
        { title: "M1", objectives: [{ title: "O1" }, { title: "O2" }] },
        { title: "M2", objectives: [{ title: "O3" }] },
      ],
    },
    { title: "P2", modules: [{ title: "M3", objectives: [{ title: "O4" }] }] },
  ],
});

describe("editPlan", () => {
  it("renames at every depth without mutating the input", () => {
    const plan = base();
    const next = renameNode(renameNode(renameNode(plan, [0], "A"), [0, 1], "B"), [0, 0, 1], "C");
    expect(next.phases[0].title).toBe("A");
    expect(next.phases[0].modules[1].title).toBe("B");
    expect(next.phases[0].modules[0].objectives[1].title).toBe("C");
    expect(plan.phases[0].title).toBe("P1");
  });

  it("removes an objective and keeps the rest", () => {
    const next = removeNode(base(), [0, 0, 0]);
    expect(next.phases[0].modules[0].objectives.map((o) => o.title)).toEqual(["O2"]);
  });

  it("prunes a module and phase emptied by removing its last objective", () => {
    const next = removeNode(removeNode(base(), [1, 0, 0]), [0, 1, 0]);
    expect(next.phases).toHaveLength(1);
    expect(next.phases[0].modules.map((m) => m.title)).toEqual(["M1"]);
  });

  it("counts phases, modules and objectives", () => {
    expect(countPlan(base())).toEqual({ phases: 2, modules: 3, objectives: 4 });
  });

  it("is committable only with non-empty titles and at least one objective", () => {
    expect(isCommittable(base())).toBe(true);
    expect(isCommittable(renameNode(base(), [0, 0, 0], "  "))).toBe(false);
    expect(isCommittable({ phases: [] })).toBe(false);
  });
});
