import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Loader2, Trash2 } from "lucide-react";
import { createJourney, fetchTopics, previewJourneyPlan } from "@/services/api";
import { extractApiErrorMessage } from "@/utils/apiError";
import type {
  EditablePlan,
  PlanDepth,
  PlanPreviewResponseBody,
  TopicSummary,
} from "@/types";
import { countPlan, isCommittable, removeNode, renameNode } from "./editPlan";

const DEPTHS: { value: PlanDepth; label: string }[] = [
  { value: "survey", label: "Survey (fast overview)" },
  { value: "standard", label: "Standard" },
  { value: "deep", label: "Deep (full coverage)" },
];

/**
 * Goal-driven onboarding (issue #6): state a goal, preview an editable
 * syllabus, trim or rename it, then commit it as a journey. The preview
 * persists nothing; commit sends the edited plan so the learner resumes
 * from the reader without re-prompting.
 */
export default function JourneyPlanPage() {
  const navigate = useNavigate();
  const [topics, setTopics] = useState<TopicSummary[]>([]);
  const [topicId, setTopicId] = useState("");
  const [goal, setGoal] = useState("");
  const [level, setLevel] = useState("");
  const [hours, setHours] = useState(5);
  const [depth, setDepth] = useState<PlanDepth>("standard");
  const [preview, setPreview] = useState<PlanPreviewResponseBody | null>(null);
  const [plan, setPlan] = useState<EditablePlan | null>(null);
  const [busy, setBusy] = useState<"preview" | "commit" | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    fetchTopics()
      .then((list) => {
        if (!cancelled) setTopics(list);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(extractApiErrorMessage(err, "Could not load topics."));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const canPreview = goal.trim() !== "" && topicId !== "" && busy === null;

  async function onPreview() {
    setBusy("preview");
    setError("");
    try {
      const res = await previewJourneyPlan({
        goal: goal.trim(),
        source_type: "static_topic",
        source_topic_id: topicId,
        target_level: level,
        available_hours_per_week: hours,
        depth,
      });
      setPreview(res);
      setPlan(res.plan);
    } catch (err) {
      setError(extractApiErrorMessage(err, "Could not build a plan preview."));
    } finally {
      setBusy(null);
    }
  }

  async function onCommit() {
    if (!preview || !plan || !isCommittable(plan)) return;
    setBusy("commit");
    setError("");
    try {
      const inputs = (preview.provenance.inputs ?? {}) as Record<string, unknown>;
      const { journey } = await createJourney({
        title: preview.title,
        goal: goal.trim(),
        source_type: "static_topic",
        source_topic_id: topicId,
        level: preview.level,
        plan,
        plan_provenance: inputs,
      });
      navigate(`/journeys/${journey.id}`);
    } catch (err) {
      setError(extractApiErrorMessage(err, "Could not create the journey."));
      setBusy(null);
    }
  }

  const counts = plan ? countPlan(plan) : null;

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-4">
      <h1 className="text-2xl font-semibold">Plan your learning journey</h1>

      <form
        className="space-y-3"
        onSubmit={(e) => {
          e.preventDefault();
          if (canPreview) void onPreview();
        }}
      >
        <label className="block">
          <span className="text-sm font-medium">What do you want to achieve?</span>
          <textarea
            className="mt-1 w-full rounded border p-2"
            rows={3}
            maxLength={2000}
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
          />
        </label>
        <label className="block">
          <span className="text-sm font-medium">Topic</span>
          <select
            className="mt-1 w-full rounded border p-2"
            value={topicId}
            onChange={(e) => setTopicId(e.target.value)}
          >
            <option value="">Choose a topic</option>
            {topics.map((t) => (
              <option key={t.id} value={t.id}>
                {t.title}
              </option>
            ))}
          </select>
        </label>
        <div className="grid grid-cols-3 gap-3">
          <label className="block">
            <span className="text-sm font-medium">Target level</span>
            <select
              className="mt-1 w-full rounded border p-2"
              value={level}
              onChange={(e) => setLevel(e.target.value)}
            >
              <option value="">Topic default</option>
              <option value="junior">Junior</option>
              <option value="mid">Mid</option>
              <option value="senior">Senior</option>
            </select>
          </label>
          <label className="block">
            <span className="text-sm font-medium">Hours per week</span>
            <input
              className="mt-1 w-full rounded border p-2"
              type="number"
              min={1}
              max={80}
              value={hours}
              onChange={(e) =>
                setHours(Math.min(80, Math.max(1, Number(e.target.value) || 1)))
              }
            />
          </label>
          <label className="block">
            <span className="text-sm font-medium">Depth</span>
            <select
              className="mt-1 w-full rounded border p-2"
              value={depth}
              onChange={(e) => setDepth(e.target.value as PlanDepth)}
            >
              {DEPTHS.map((d) => (
                <option key={d.value} value={d.value}>
                  {d.label}
                </option>
              ))}
            </select>
          </label>
        </div>
        <button
          type="submit"
          disabled={!canPreview}
          className="rounded bg-blue-600 px-4 py-2 text-white disabled:opacity-50"
        >
          {busy === "preview" ? (
            <Loader2 className="inline h-4 w-4 animate-spin" aria-hidden="true" />
          ) : null}{" "}
          Preview syllabus
        </button>
      </form>

      {error && (
        <p role="alert" className="text-red-600">
          {error}
        </p>
      )}

      {preview && plan && counts && (
        <section aria-label="Syllabus preview" className="space-y-4">
          <h2 className="text-xl font-semibold">{preview.title}</h2>
          <p data-testid="plan-stats" className="text-sm text-gray-600">
            {counts.modules} modules, {counts.objectives} objectives, about{" "}
            {preview.stats.estimated_weeks} weeks at {hours} h/week
            {preview.stats.review_objective_count > 0
              ? `, ${preview.stats.review_objective_count} review`
              : ""}
          </p>
          {plan.phases.map((phase, pi) => (
            <div key={pi} className="space-y-2 rounded border p-3">
              <div className="flex gap-2">
                <input
                  aria-label={`Phase ${pi + 1} title`}
                  className="flex-1 rounded border p-1 font-medium"
                  value={phase.title}
                  onChange={(e) => setPlan(renameNode(plan, [pi], e.target.value))}
                />
                <button
                  type="button"
                  aria-label={`Remove phase ${pi + 1}`}
                  onClick={() => setPlan(removeNode(plan, [pi]))}
                >
                  <Trash2 className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
              {phase.modules.map((mod, mi) => (
                <div key={mi} className="ml-4 space-y-1">
                  <div className="flex gap-2">
                    <input
                      aria-label={`Module ${pi + 1}.${mi + 1} title`}
                      className="flex-1 rounded border p-1"
                      value={mod.title}
                      onChange={(e) => setPlan(renameNode(plan, [pi, mi], e.target.value))}
                    />
                    <button
                      type="button"
                      aria-label={`Remove module ${pi + 1}.${mi + 1}`}
                      onClick={() => setPlan(removeNode(plan, [pi, mi]))}
                    >
                      <Trash2 className="h-4 w-4" aria-hidden="true" />
                    </button>
                  </div>
                  {mod.objectives.map((obj, oi) => (
                    <div key={oi} className="ml-4 flex items-center gap-2">
                      <input
                        aria-label={`Objective ${pi + 1}.${mi + 1}.${oi + 1} title`}
                        className="flex-1 rounded border p-1 text-sm"
                        value={obj.title}
                        onChange={(e) =>
                          setPlan(renameNode(plan, [pi, mi, oi], e.target.value))
                        }
                      />
                      {obj.coverage === "review_suggested" && (
                        <span className="text-xs text-amber-700">Review</span>
                      )}
                      {obj.coverage === "uncovered" && (
                        <span className="text-xs text-gray-500">New</span>
                      )}
                      <button
                        type="button"
                        aria-label={`Remove objective ${pi + 1}.${mi + 1}.${oi + 1}`}
                        onClick={() => setPlan(removeNode(plan, [pi, mi, oi]))}
                      >
                        <Trash2 className="h-4 w-4" aria-hidden="true" />
                      </button>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          ))}
          <button
            type="button"
            disabled={!isCommittable(plan) || busy !== null}
            onClick={() => void onCommit()}
            className="rounded bg-green-600 px-4 py-2 text-white disabled:opacity-50"
          >
            {busy === "commit" ? "Creating..." : "Start this journey"}
          </button>
        </section>
      )}
    </div>
  );
}
