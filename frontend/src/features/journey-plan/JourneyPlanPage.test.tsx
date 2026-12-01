import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import JourneyPlanPage from "./JourneyPlanPage";
import { createJourney, fetchTopics, previewJourneyPlan } from "@/services/api";
import type { PlanPreviewResponseBody } from "@/types";

vi.mock("@/services/api", () => ({
  fetchTopics: vi.fn(),
  previewJourneyPlan: vi.fn(),
  createJourney: vi.fn(),
}));

const preview: PlanPreviewResponseBody = {
  api_version: "1",
  title: "Distributed Systems",
  track: "system_design",
  level: "senior",
  plan: {
    phases: [
      {
        title: "Foundations",
        modules: [
          {
            title: "Consensus",
            objectives: [
              { title: "Explain Raft", coverage: "review_suggested" },
              { title: "Compare Paxos", coverage: "uncovered" },
            ],
          },
        ],
      },
    ],
  },
  provenance: { inputs: { goal: "pass staff interview", depth: "standard" } },
  stats: { module_count: 1, objective_count: 2, review_objective_count: 1, estimated_weeks: 1 },
};

function renderPage() {
  return render(
    <MemoryRouter initialEntries={["/journeys/new"]}>
      <Routes>
        <Route path="/journeys/new" element={<JourneyPlanPage />} />
        <Route path="/journeys/:id" element={<div>reader j9</div>} />
      </Routes>
    </MemoryRouter>,
  );
}

async function fillAndPreview() {
  renderPage();
  await screen.findByRole("option", { name: "Distributed Systems" });
  fireEvent.change(screen.getByLabelText(/what do you want to achieve/i), {
    target: { value: " pass staff interview " },
  });
  fireEvent.change(screen.getByLabelText("Topic"), { target: { value: "ds" } });
  fireEvent.click(screen.getByRole("button", { name: /preview syllabus/i }));
  await screen.findByLabelText("Phase 1 title");
}

describe("JourneyPlanPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchTopics).mockResolvedValue([
      {
        id: "ds",
        title: "Distributed Systems",
        description: "",
        track: "system_design",
        levels: ["senior"],
        section_count: 3,
        estimated_questions: 10,
      },
    ]);
    vi.mocked(previewJourneyPlan).mockResolvedValue(structuredClone(preview));
  });

  it("disables preview until a goal and topic are chosen", async () => {
    renderPage();
    await screen.findByRole("option", { name: "Distributed Systems" });
    expect(screen.getByRole("button", { name: /preview syllabus/i })).toBeDisabled();
  });

  it("sends the trimmed goal and shows the editable plan with coverage hints", async () => {
    await fillAndPreview();
    expect(previewJourneyPlan).toHaveBeenCalledWith(
      expect.objectContaining({
        goal: "pass staff interview",
        source_type: "static_topic",
        source_topic_id: "ds",
        available_hours_per_week: 5,
        depth: "standard",
      }),
    );
    expect(screen.getByText("Review")).toBeInTheDocument();
    expect(screen.getByText("New")).toBeInTheDocument();
    expect(screen.getByTestId("plan-stats")).toHaveTextContent("1 modules, 2 objectives");
  });

  it("commits the edited plan (rename + removal) with provenance and opens the reader", async () => {
    vi.mocked(createJourney).mockResolvedValue({ journey: { id: "j9" } as never });
    await fillAndPreview();
    fireEvent.change(screen.getByLabelText("Phase 1 title"), { target: { value: "Core" } });
    fireEvent.click(screen.getByLabelText("Remove objective 1.1.2"));
    expect(screen.getByTestId("plan-stats")).toHaveTextContent("1 objectives");
    fireEvent.click(screen.getByRole("button", { name: /start this journey/i }));
    await screen.findByText("reader j9");
    const body = vi.mocked(createJourney).mock.calls[0][0];
    expect(body.plan?.phases[0].title).toBe("Core");
    expect(body.plan?.phases[0].modules[0].objectives.map((o) => o.title)).toEqual([
      "Explain Raft",
    ]);
    expect(body.plan_provenance).toEqual({ goal: "pass staff interview", depth: "standard" });
    expect(body.source_topic_id).toBe("ds");
  });

  it("blocks commit when the whole plan is removed", async () => {
    await fillAndPreview();
    fireEvent.click(screen.getByLabelText("Remove phase 1"));
    expect(screen.getByRole("button", { name: /start this journey/i })).toBeDisabled();
    expect(createJourney).not.toHaveBeenCalled();
  });

  it("shows an error and stays on the page when preview fails", async () => {
    vi.mocked(previewJourneyPlan).mockRejectedValue(new Error("boom"));
    renderPage();
    await screen.findByRole("option", { name: "Distributed Systems" });
    fireEvent.change(screen.getByLabelText(/what do you want to achieve/i), {
      target: { value: "g" },
    });
    fireEvent.change(screen.getByLabelText("Topic"), { target: { value: "ds" } });
    fireEvent.click(screen.getByRole("button", { name: /preview syllabus/i }));
    await waitFor(() => expect(screen.getByRole("alert")).toBeInTheDocument());
    expect(screen.queryByLabelText("Phase 1 title")).not.toBeInTheDocument();
  });

  it("surfaces a commit failure without navigating", async () => {
    vi.mocked(createJourney).mockRejectedValue(new Error("nope"));
    await fillAndPreview();
    fireEvent.click(screen.getByRole("button", { name: /start this journey/i }));
    await screen.findByRole("alert");
    expect(screen.queryByText("reader j9")).not.toBeInTheDocument();
  });
});
