import { AlertTriangle, Loader2 } from "lucide-react";
import MarkdownRenderer from "@/components/common/MarkdownRenderer";
import DifficultyBadge from "@/components/common/DifficultyBadge";
import type { JourneyQuestionContent } from "@/types";

interface QuestionContentProps {
  /** Persisted payload for the active slot; null while ungenerated. */
  question: JourneyQuestionContent | null;
  /** Mode-policy reveal state: answers stay hidden until true. */
  contentVisible: boolean;
  loading: boolean;
  error: string;
  onRetry: () => void;
}

/**
 * Question prompt + answer content for the study reader (issue #15).
 *
 * The prompt is always visible so the learner can attempt; the answer,
 * source quote and reasoning summary only render once the active mode's
 * reveal policy allows it, so practice/review/interview modes never leak
 * the answer before the attempt. Nothing here writes to global stores:
 * the page owns the fetched payload for the active slot only.
 */
export default function QuestionContent({
  question,
  contentVisible,
  loading,
  error,
  onRetry,
}: QuestionContentProps) {
  if (loading) {
    return (
      <div
        className="mt-6 flex items-center gap-2 text-sm text-udemy-text-muted"
        role="status"
        aria-label="Loading question"
      >
        <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
        Loading question…
      </div>
    );
  }

  if (error) {
    return (
      <div role="alert" className="mt-6 flex items-center gap-2 text-sm text-udemy-danger">
        <AlertTriangle className="h-4 w-4" aria-hidden="true" />
        <span>{error}</span>
        <button type="button" onClick={onRetry} className="underline">
          Try again
        </button>
      </div>
    );
  }

  if (!question) {
    return (
      <p className="mt-6 text-sm text-udemy-text-muted">
        This question has not been generated yet. Generation fills reserved
        slots in batches; check back once the batch completes.
      </p>
    );
  }

  return (
    <div className="mt-6">
      <div className="flex items-start justify-between gap-3">
        <h2 className="text-lg font-semibold text-udemy-text">{question.question}</h2>
        {question.difficulty && <DifficultyBadge difficulty={question.difficulty} />}
      </div>

      {contentVisible ? (
        <div className="mt-4 space-y-4">
          {question.answer && (
            <section aria-label="Answer">
              <MarkdownRenderer content={question.answer} />
            </section>
          )}
          {question.source_quote && (
            <blockquote className="border-l-4 border-udemy-border pl-3 text-sm italic text-udemy-text-muted">
              {question.source_quote}
            </blockquote>
          )}
          {question.reasoning_summary && (
            <p className="text-sm text-udemy-text-muted">
              <span className="font-medium text-udemy-text">Why this matters: </span>
              {question.reasoning_summary}
            </p>
          )}
        </div>
      ) : (
        <p className="mt-4 text-sm text-udemy-text-muted">
          Answer hidden until you reveal it.
        </p>
      )}
    </div>
  );
}
