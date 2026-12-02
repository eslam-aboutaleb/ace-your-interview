import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import QuestionContent from "./QuestionContent";
import type { JourneyQuestionContent } from "@/types";

const sample: JourneyQuestionContent = {
  question: "Explain how a database index speeds up reads.",
  answer: "An index keeps a **sorted structure** for fast lookups.",
  difficulty: "medium",
  learning_objective: "Explain index structures",
  source_section: "Storage and indexing",
  source_quote: "Indexes trade write cost for read speed.",
  reasoning_summary: "Core storage concept",
};

describe("QuestionContent", () => {
  it("announces a loading state", () => {
    render(
      <QuestionContent
        question={null}
        contentVisible
        loading
        error=""
        onRetry={() => {}}
      />,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Loading question");
  });

  it("shows a retryable error", () => {
    const onRetry = vi.fn();
    render(
      <QuestionContent
        question={null}
        contentVisible
        loading={false}
        error="The question could not be loaded."
        onRetry={onRetry}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("explains when the slot is not generated yet", () => {
    render(
      <QuestionContent
        question={null}
        contentVisible
        loading={false}
        error=""
        onRetry={() => {}}
      />,
    );
    expect(
      screen.getByText(/has not been generated yet/),
    ).toBeInTheDocument();
  });

  it("always shows the prompt and renders the answer when visible", () => {
    render(
      <QuestionContent
        question={sample}
        contentVisible
        loading={false}
        error=""
        onRetry={() => {}}
      />,
    );
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "Explain how a database index speeds up reads.",
      }),
    ).toBeInTheDocument();
    expect(screen.getByText(/sorted structure/)).toBeInTheDocument();
    expect(
      screen.getByText("Indexes trade write cost for read speed."),
    ).toBeInTheDocument();
    expect(screen.getByText(/Core storage concept/)).toBeInTheDocument();
  });

  it("keeps the answer hidden until reveal", () => {
    render(
      <QuestionContent
        question={sample}
        contentVisible={false}
        loading={false}
        error=""
        onRetry={() => {}}
      />,
    );
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "Explain how a database index speeds up reads.",
      }),
    ).toBeInTheDocument();
    expect(screen.queryByText(/sorted structure/)).not.toBeInTheDocument();
    expect(
      screen.getByText("Answer hidden until you reveal it."),
    ).toBeInTheDocument();
  });
});
