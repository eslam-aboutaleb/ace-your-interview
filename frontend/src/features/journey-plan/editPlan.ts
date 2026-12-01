import type { EditablePlan } from "@/types";

/** Pure, immutable edit helpers for the syllabus preview (issue #6). */

export function renameNode(
  plan: EditablePlan,
  path: number[],
  title: string,
): EditablePlan {
  const next = structuredClone(plan);
  const node = resolve(next, path);
  if (node) node.title = title;
  return next;
}

/** Remove a phase (path length 1), module (2) or objective (3). */
export function removeNode(plan: EditablePlan, path: number[]): EditablePlan {
  const next = structuredClone(plan);
  const [p, m, o] = path;
  if (path.length === 1) next.phases.splice(p, 1);
  else if (path.length === 2) next.phases[p]?.modules.splice(m, 1);
  else if (path.length === 3) next.phases[p]?.modules[m]?.objectives.splice(o, 1);
  return prune(next);
}

/** Drop containers emptied by a removal; the backend rejects empty ones. */
function prune(plan: EditablePlan): EditablePlan {
  for (const phase of plan.phases) {
    phase.modules = phase.modules.filter((mod) => mod.objectives.length > 0);
  }
  plan.phases = plan.phases.filter((phase) => phase.modules.length > 0);
  return plan;
}

export interface PlanCounts {
  phases: number;
  modules: number;
  objectives: number;
}

export function countPlan(plan: EditablePlan): PlanCounts {
  let modules = 0;
  let objectives = 0;
  for (const phase of plan.phases) {
    modules += phase.modules.length;
    for (const mod of phase.modules) objectives += mod.objectives.length;
  }
  return { phases: plan.phases.length, modules, objectives };
}

/** A plan can be committed only if every title is non-empty and one objective remains. */
export function isCommittable(plan: EditablePlan): boolean {
  if (plan.phases.length === 0) return false;
  return plan.phases.every(
    (phase) =>
      phase.title.trim() !== "" &&
      phase.modules.length > 0 &&
      phase.modules.every(
        (mod) =>
          mod.title.trim() !== "" &&
          mod.objectives.length > 0 &&
          mod.objectives.every((obj) => obj.title.trim() !== ""),
      ),
  );
}

function resolve(plan: EditablePlan, path: number[]): { title: string } | undefined {
  const [p, m, o] = path;
  const phase = plan.phases[p];
  if (path.length === 1) return phase;
  const mod = phase?.modules[m];
  if (path.length === 2) return mod;
  return mod?.objectives[o];
}
