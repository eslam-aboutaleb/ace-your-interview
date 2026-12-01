import { Routes, Route, Navigate, Outlet } from "react-router-dom";
import { AnimatePresence } from "framer-motion";
import { useEffect, useRef } from "react";
import { Loader2 } from "lucide-react";
import Layout from "@/components/Layout/Layout";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import Dashboard from "@/pages/Dashboard";
import TopicsList from "@/pages/TopicsList";
import CustomTopicBuild from "@/pages/CustomTopicBuild";
import TopicStudy from "@/pages/TopicStudy";
import QuizMode from "@/pages/QuizMode";
import ReviewQueue from "@/pages/ReviewQueue";
import StudyPlan from "@/pages/StudyPlan";
import ReadinessPage from "@/pages/ReadinessPage";
import OnboardingPage from "@/pages/OnboardingPage";
import DocumentsPage from "@/pages/DocumentsPage";
import DecksPage from "@/pages/DecksPage";
import Settings from "@/pages/Settings";
import UserSettings from "@/pages/UserSettings";
import LoginPage from "@/pages/LoginPage";
import InterviewSetup from "@/pages/InterviewSetup";
import InterviewSessionPage from "@/pages/InterviewSessionPage";
import InterviewReportPage from "@/pages/InterviewReportPage";
import InterviewTrendsPage from "@/pages/InterviewTrends";
import StarStoriesPage from "@/pages/StarStoriesPage";
import AnalyticsPage from "@/pages/AnalyticsPage";
import ExamPage from "@/pages/ExamPage";
import { fetchTopicMastery, fetchUserSettings, updateUserPreferences } from "@/services/api";
import { isStudyReaderEnabled } from "@/features/study-reader/flag";
import StudyReaderPage from "@/features/study-reader/pages/StudyReaderPage";
import JourneyPlanPage from "@/features/journey-plan/JourneyPlanPage";
import { useAuthStore } from "@/store/authStore";
import { useProgressStore } from "@/store/progressStore";
import { useSettingsStore } from "@/store/settingsStore";
import type { UserPreferences } from "@/types";

function PublicRoute() {
  const { isLoading, checkAuth } = useAuthStore();

  useEffect(() => {
    checkAuth();
  }, [checkAuth]);

  if (isLoading) {
    return (
      <div className="min-h-screen bg-udemy-bg flex items-center justify-center">
        <Loader2 className="w-8 h-8 text-udemy-purple animate-spin" />
      </div>
    );
  }

  return <Outlet />;
}

export function ProtectedRoute() {
  const { isAuthenticated, isLoading, checkAuth } = useAuthStore();
  const hydratedRef = useRef(false);
  const hydrateFromServer = useSettingsStore((s) => s.hydrateFromServer);
  const hydrateMasteryFromServer = useProgressStore(
    (s) => s.hydrateMasteryFromServer,
  );
  const localLLMSource = useSettingsStore((s) => s.llmSource);
  const localProvider = useSettingsStore((s) => s.provider);
  const localModel = useSettingsStore((s) => s.model);
  const localTemperature = useSettingsStore((s) => s.temperature);
  const localMaxTokens = useSettingsStore((s) => s.maxTokens);
  const localRequireAnswerReveal = useSettingsStore(
    (s) => s.requireAnswerReveal,
  );

  useEffect(() => {
    checkAuth();
  }, [checkAuth]);

  // Reconcile the client-side mastery mirror with the server's FSRS
  // state on session load (server wins; see store/masteryMerge.ts).
  // Local echo writes stay until this hydration lands, so the store
  // doubles as an optimistic cache for offline work.
  useEffect(() => {
    if (!isAuthenticated || isLoading) return;
    let active = true;
    fetchTopicMastery()
      .then((res) => {
        if (active) hydrateMasteryFromServer(res);
      })
      .catch(() => {
        // ignore mastery bootstrap failures (offline / learning disabled)
      });
    return () => {
      active = false;
    };
  }, [isAuthenticated, isLoading, hydrateMasteryFromServer]);

  useEffect(() => {
    if (!isAuthenticated) {
      hydratedRef.current = false;
      return;
    }
    if (isLoading || hydratedRef.current) return;

    let active = true;
    (async () => {
      try {
        const res = await fetchUserSettings();
        const allowedProviders = new Set(res.providers.map((p) => p.provider));

        let prefs = res.preferences;

        if (!res.has_saved_preferences) {
          const provider = allowedProviders.has(
            localProvider as UserPreferences["provider"],
          )
            ? (localProvider as UserPreferences["provider"])
            : res.preferences.provider;
          const modelOptions =
            res.providers.find((p) => p.provider === provider)?.models || [];
          const model =
            localModel && modelOptions.includes(localModel) ? localModel : "";
          const seedPayload: UserPreferences = {
            provider,
            model,
            temperature: localTemperature,
            max_tokens: localMaxTokens,
            auth_mode: provider === "google" ? "api_key" : "api_key",
            llm_source: localLLMSource,
            require_answer_reveal: localRequireAnswerReveal,
          };
          prefs = await updateUserPreferences(seedPayload);
        }

        if (!active) return;
        hydrateFromServer({
          llmSource: prefs.llm_source,
          provider: prefs.provider,
          model: prefs.model,
          temperature: prefs.temperature,
          maxTokens: prefs.max_tokens,
          requireAnswerReveal: prefs.require_answer_reveal,
        });
      } catch (e) {
        console.error(e);
      } finally {
        if (active) hydratedRef.current = true;
      }
    })();

    return () => {
      active = false;
    };
  }, [
    hydrateFromServer,
    isAuthenticated,
    isLoading,
    localProvider,
    localLLMSource,
    localModel,
    localTemperature,
    localMaxTokens,
    localRequireAnswerReveal,
  ]);

  if (isLoading) {
    return (
      <div className="min-h-screen bg-udemy-bg flex items-center justify-center">
        <Loader2 className="w-8 h-8 text-udemy-purple animate-spin" />
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace />;
  }

  return <Outlet />;
}

function AdminRoute({ children }: { children: React.ReactNode }) {
  const user = useAuthStore((s) => s.user);
  if (!user?.is_admin) {
    return <Navigate to="/user-settings" replace />;
  }
  return <>{children}</>;
}

export default function App() {
  return (
    <AnimatePresence mode="wait">
      <Routes>
        <Route
          path="/login"
          element={
            <ErrorBoundary>
              <LoginPage />
            </ErrorBoundary>
          }
        />
        <Route element={<PublicRoute />}>
          <Route
            path="/"
            element={
              <ErrorBoundary>
                <Layout />
              </ErrorBoundary>
            }
          >
            <Route
              index
              element={
                <ErrorBoundary>
                  <Dashboard />
                </ErrorBoundary>
              }
            />
            <Route
              path="topics"
              element={
                <ErrorBoundary>
                  <TopicsList />
                </ErrorBoundary>
              }
            />
            <Route
              path="topics/:topicId"
              element={
                <ErrorBoundary>
                  <TopicStudy />
                </ErrorBoundary>
              }
            />
          </Route>
        </Route>
        <Route element={<ProtectedRoute />}>
          <Route
            path="/"
            element={
              <ErrorBoundary>
                <Layout />
              </ErrorBoundary>
            }
          >
            <Route
              path="topics/custom/build"
              element={
                <ErrorBoundary>
                  <CustomTopicBuild />
                </ErrorBoundary>
              }
            />
            <Route
              path="quiz"
              element={
                <ErrorBoundary>
                  <QuizMode />
                </ErrorBoundary>
              }
            />
            <Route
              path="quiz/:topicId"
              element={
                <ErrorBoundary>
                  <QuizMode />
                </ErrorBoundary>
              }
            />
            <Route
              path="review"
              element={
                <ErrorBoundary>
                  <ReviewQueue />
                </ErrorBoundary>
              }
            />
            <Route
              path="study-plan"
              element={
                <ErrorBoundary>
                  <StudyPlan />
                </ErrorBoundary>
              }
            />
            <Route
              path="readiness"
              element={
                <ErrorBoundary>
                  <ReadinessPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="onboarding"
              element={
                <ErrorBoundary>
                  <OnboardingPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="documents"
              element={
                <ErrorBoundary>
                  <DocumentsPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="decks"
              element={
                <ErrorBoundary>
                  <DecksPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="interview"
              element={
                <ErrorBoundary>
                  <InterviewSetup />
                </ErrorBoundary>
              }
            />
            <Route
              path="interview/trends"
              element={
                <ErrorBoundary>
                  <InterviewTrendsPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="interview/:sessionId"
              element={
                <ErrorBoundary>
                  <InterviewSessionPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="interview/:sessionId/report"
              element={
                <ErrorBoundary>
                  <InterviewReportPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="star-stories"
              element={
                <ErrorBoundary>
                  <StarStoriesPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="analytics"
              element={
                <ErrorBoundary>
                  <AnalyticsPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="exams"
              element={
                <ErrorBoundary>
                  <ExamPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="user-settings"
              element={
                <ErrorBoundary>
                  <UserSettings />
                </ErrorBoundary>
              }
            />
            {isStudyReaderEnabled() && (
              <>
                <Route
                  path="journeys/new"
                  element={
                    <ErrorBoundary>
                      <JourneyPlanPage />
                    </ErrorBoundary>
                  }
                />
                <Route
                  path="journeys/:journeyId"
                  element={
                    <ErrorBoundary>
                      <StudyReaderPage />
                    </ErrorBoundary>
                  }
                />
                <Route
                  path="journeys/:journeyId/batches/:batchId/questions/:questionId"
                  element={
                    <ErrorBoundary>
                      <StudyReaderPage />
                    </ErrorBoundary>
                  }
                />
              </>
            )}
            <Route
              path="settings"
              element={
                <ErrorBoundary>
                  <AdminRoute>
                    <Settings />
                  </AdminRoute>
                </ErrorBoundary>
              }
            />
          </Route>
        </Route>
      </Routes>
    </AnimatePresence>
  );
}
