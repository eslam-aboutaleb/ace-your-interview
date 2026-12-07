/* ── API types matching the backend schemas ──────────────── */

export type LearningTrack =
  | "backend"
  | "frontend"
  | "system_design"
  | "ai_stack";
export type InterviewLevel = "junior" | "mid" | "senior";
/** Generation level: a pinned level, or `"auto"` to take the server's
 *  history-derived recommendation (see `resolved_level` on the responses). */
export type GenerationLevel = InterviewLevel | "auto";
export type ResponseDetail = "concise" | "very_detailed";
export type InterviewType =
  | "behavioral"
  | "technical"
  | "system_design"
  | "ai_fundamentals"
  | "coding"
  | "mixed";
export type InterviewerStyle = "supportive" | "neutral" | "challenging";
export type FeedbackMode = "concise" | "deep";

export interface TopicSummary {
  id: string;
  title: string;
  description: string;
  track: LearningTrack;
  levels: InterviewLevel[];
  section_count: number;
  estimated_questions: number;
}

export interface TopicSection {
  heading: string;
  content: string;
}

export interface TopicDetail {
  id: string;
  title: string;
  description: string;
  track: LearningTrack;
  levels: InterviewLevel[];
  sections: TopicSection[];
  raw_content: string;
  requires_programming: boolean;
  language_options: string[];
  selected_language: string;
  response_detail: ResponseDetail;
  is_dynamic_topic: boolean;
  content_ready: boolean;
}

export type TopicVideosStatus =
  | "enabled"
  | "disabled_quota_exhausted"
  | "probe"
  | "disabled_config";

export interface VideoResource {
  video_id: string;
  title: string;
  url: string;
  channel: string;
  duration_seconds: number;
  thumbnail_url: string;
  published_at: string;
  source: string;
}

export interface TopicVideosStatusResponse {
  enabled: boolean;
  status: TopicVideosStatus;
  disabled_until: string;
  reason: string;
}

export interface TopicSectionVideosResponse extends TopicVideosStatusResponse {
  topic_id: string;
  section_index: number;
  section_heading: string;
  videos: VideoResource[];
  source: string;
  cached: boolean;
}

export interface TopicVideoMetricsResponse {
  status: TopicVideosStatus;
  disabled_until: string;
  reason: string;
  hidden_now: boolean;
  hidden_days_last_7: number;
  hidden_days_last_30: number;
  hidden_frequency_weekly: Array<{
    week_start: string;
    hidden_events: number;
  }>;
  panel_views_30d: number;
  video_clicks_30d: number;
  ctr_30d: number;
  reenabled_at: string;
  panel_views_since_reenable: number;
  clicks_since_reenable: number;
  ctr_since_reenable: number;
}

export interface CreateCustomTopicRequest {
  topic: string;
  target_sections?: number;
  llm_config?: LLMConfig;
}

export interface CustomTopicStreamStartEvent {
  type: "start";
  topic: string;
  target_sections: number;
}

export interface CustomTopicStreamProgressEvent {
  type: "progress";
  stage: "analyzing" | "batching" | "ready";
  message: string;
  elapsed_seconds?: number;
  batch_index?: number;
  batch_count?: number;
  generated_sections?: number;
  target_sections?: number;
}

export interface CustomTopicStreamSectionEvent {
  type: "section";
  index: number;
  total_sections: number;
  heading: string;
  content: string;
}

export interface CustomTopicStreamDoneEvent {
  type: "done";
  topic: TopicDetail;
}

export interface CustomTopicStreamErrorEvent {
  type: "error";
  code:
    | "llm_service_approval_required"
    | "study_app_llm_not_assigned"
    | "personal_credential_required"
    | "generation_failed";
  message: string;
}

export type CustomTopicStreamEvent =
  | CustomTopicStreamStartEvent
  | CustomTopicStreamProgressEvent
  | CustomTopicStreamSectionEvent
  | CustomTopicStreamDoneEvent
  | CustomTopicStreamErrorEvent;

export interface CustomTopicStreamHandlers {
  onStart?: (event: CustomTopicStreamStartEvent) => void;
  onProgress?: (event: CustomTopicStreamProgressEvent) => void;
  onSection?: (event: CustomTopicStreamSectionEvent) => void;
  onDone?: (event: CustomTopicStreamDoneEvent) => void;
  onError?: (event: CustomTopicStreamErrorEvent) => void;
}

export interface GenerateTopicContentRequest {
  preferred_language: string;
  target_sections?: number;
  force_regenerate?: boolean;
  llm_config?: LLMConfig;
}

export interface TopicContentStreamStartEvent {
  type: "start";
  topic_id: string;
  preferred_language: string;
  target_sections: number;
}

export interface TopicContentStreamProgressEvent {
  type: "progress";
  stage: "analyzing" | "batching" | "ready";
  message: string;
  elapsed_seconds?: number;
  batch_index?: number;
  batch_count?: number;
  generated_sections?: number;
  target_sections?: number;
}

export interface TopicContentStreamSectionEvent {
  type: "section";
  index: number;
  total_sections: number;
  heading: string;
  content: string;
}

export interface TopicContentStreamDoneEvent {
  type: "done";
  topic: TopicDetail;
}

export interface TopicContentStreamErrorEvent {
  type: "error";
  code:
    | "llm_service_approval_required"
    | "study_app_llm_not_assigned"
    | "personal_credential_required"
    | "generation_failed";
  message: string;
}

export type TopicContentStreamEvent =
  | TopicContentStreamStartEvent
  | TopicContentStreamProgressEvent
  | TopicContentStreamSectionEvent
  | TopicContentStreamDoneEvent
  | TopicContentStreamErrorEvent;

export interface TopicContentStreamHandlers {
  onStart?: (event: TopicContentStreamStartEvent) => void;
  onProgress?: (event: TopicContentStreamProgressEvent) => void;
  onSection?: (event: TopicContentStreamSectionEvent) => void;
  onDone?: (event: TopicContentStreamDoneEvent) => void;
  onError?: (event: TopicContentStreamErrorEvent) => void;
}

export interface QuestionAnswer {
  question: string;
  answer: string;
  difficulty: "easy" | "medium" | "hard";
}

export interface QuestionAnswerV2 {
  question_id: string;
  topic_id: string;
  question: string;
  answer: string;
  difficulty: "easy" | "medium" | "hard";
  learning_objective: string;
  source_section: string;
  source_quote: string;
  reasoning_summary: string;
}

export interface LLMConfig {
  provider: string;
  model: string;
  temperature: number;
  max_tokens: number;
}

export interface GenerateQuestionsRequest {
  topic_id: string;
  count: number;
  requested_total_count?: number;
  existing_questions?: string[];
  difficulty?: string;
  level?: GenerationLevel | null;
  response_detail?: ResponseDetail;
  preferred_language?: string;
  llm_config?: LLMConfig;
  section_title?: string;
  section_content?: string;
}

export interface GenerateQuestionsResponse {
  topic_id: string;
  topic_title: string;
  questions: QuestionAnswer[];
  provider_used: string;
  model_used: string;
  /** Level auto-resolved from the learner's history; empty when pinned. */
  resolved_level?: string;
}

export interface GenerateQuestionsV2Response {
  topic_id: string;
  topic_title: string;
  questions: QuestionAnswerV2[];
  provider_used: string;
  model_used: string;
  retries_used: number;
  malformed_items_dropped: number;
  degraded: boolean;
  requested_count: number;
  returned_count: number;
  /** Wire identifier of the prompt contract: "<prompt_name>@<version>". */
  generation_version: string;
  /** Level auto-resolved from the learner's history; empty when pinned. */
  resolved_level?: string;
}

export interface GenerateQuestionsStreamStartEvent {
  type: "start";
  topic_id: string;
  topic_title: string;
  target_count: number;
}

export interface GenerateQuestionsStreamQuestionEvent {
  type: "question";
  question: QuestionAnswerV2;
}

export interface GenerateQuestionsStreamDoneEvent {
  type: "done";
  topic_id: string;
  topic_title: string;
  generated_count: number;
  provider_used: string;
  model_used: string;
  retries_used: number;
  malformed_items_dropped: number;
  degraded: boolean;
  requested_count: number;
  returned_count: number;
  /** Level auto-resolved from the learner's history; empty when pinned. */
  resolved_level?: string;
}

export interface GenerateQuestionsStreamWarningEvent {
  type: "warning";
  code: string;
  message: string;
  topics: string[];
  topics_used: string[];
}

export interface GenerateQuestionsStreamErrorEvent {
  type: "error";
  code:
    | "llm_service_approval_required"
    | "study_app_llm_not_assigned"
    | "personal_credential_required"
    | "generation_failed";
  message: string;
}

export type GenerateQuestionsStreamEvent =
  | GenerateQuestionsStreamStartEvent
  | GenerateQuestionsStreamQuestionEvent
  | GenerateQuestionsStreamDoneEvent
  | GenerateQuestionsStreamWarningEvent
  | GenerateQuestionsStreamErrorEvent;

export interface GenerateQuestionsStreamHandlers {
  onStart?: (event: GenerateQuestionsStreamStartEvent) => void;
  onQuestion?: (event: GenerateQuestionsStreamQuestionEvent) => void;
  onDone?: (event: GenerateQuestionsStreamDoneEvent) => void;
  onWarning?: (event: GenerateQuestionsStreamWarningEvent) => void;
  onError?: (event: GenerateQuestionsStreamErrorEvent) => void;
}

export interface GenerateQuizStreamStartEvent {
  type: "start";
  target_count: number;
  topics_used: string[];
  question_types: QuizQuestionType[];
}

export interface GenerateQuizStreamProgressEvent {
  type: "progress";
  stage: "generating" | "recovering";
  message: string;
  generated_count: number;
  target_count: number;
}

export interface GenerateQuizStreamQuestionEvent {
  type: "question";
  question: QuizQuestionV2;
}

export interface GenerateQuizStreamDoneEvent {
  type: "done";
  generated_count: number;
  target_count: number;
  topics_used: string[];
  provider_used: string;
  model_used: string;
  retries_used: number;
  malformed_items_dropped: number;
  degraded: boolean;
  requested_count: number;
  returned_count: number;
  /** Level auto-resolved from the learner's history; empty when pinned. */
  resolved_level?: string;
}

export interface GenerateQuizStreamWarningEvent {
  type: "warning";
  code: string;
  message: string;
  topics: string[];
  topics_used: string[];
}

export interface GenerateQuizStreamErrorEvent {
  type: "error";
  code:
    | "llm_service_approval_required"
    | "study_app_llm_not_assigned"
    | "personal_credential_required"
    | "generation_failed";
  message: string;
}

export type GenerateQuizStreamEvent =
  | GenerateQuizStreamStartEvent
  | GenerateQuizStreamProgressEvent
  | GenerateQuizStreamQuestionEvent
  | GenerateQuizStreamDoneEvent
  | GenerateQuizStreamWarningEvent
  | GenerateQuizStreamErrorEvent;

export interface GenerateQuizStreamHandlers {
  onStart?: (event: GenerateQuizStreamStartEvent) => void;
  onProgress?: (event: GenerateQuizStreamProgressEvent) => void;
  onQuestion?: (event: GenerateQuizStreamQuestionEvent) => void;
  onDone?: (event: GenerateQuizStreamDoneEvent) => void;
  onWarning?: (event: GenerateQuizStreamWarningEvent) => void;
  onError?: (event: GenerateQuizStreamErrorEvent) => void;
}

export interface ProviderStatus {
  name: string;
  available: boolean;
  models: string[];
  backend: string;
}

export interface LLMProvidersResponse {
  providers: ProviderStatus[];
}

export interface HealthStatus {
  llm_chain: boolean;
  cli_agent: boolean;
  llm_chain_version: string;
  cli_agent_version: string;
}

export type UserAuthMode = "api_key" | "account";
export type UserLLMSource = "personal" | "study_app";
export type UserSettingsProvider = "google" | "openai" | "anthropic" | "groq";

export interface UserPreferences {
  provider: UserSettingsProvider;
  model: string;
  temperature: number;
  max_tokens: number;
  auth_mode: UserAuthMode;
  llm_source: UserLLMSource;
  require_answer_reveal: boolean;
}

export interface ProviderConnectionStatus {
  provider: UserSettingsProvider;
  models: string[];
  supports_account_connect: boolean;
  api_key_connected: boolean;
  account_connected: boolean;
  using_backend_fallback: boolean;
  backend_fallback_eligible: boolean;
}

export interface UserSettingsResponse {
  has_saved_preferences: boolean;
  preferences: UserPreferences;
  providers: ProviderConnectionStatus[];
  study_app_available: boolean;
  study_app_assignment: StudyAppAssignment | null;
}

export interface StudyAppAssignment {
  provider: UserSettingsProvider;
  model: string;
  updated_at: string;
}

export interface LLMAssignmentUserItem {
  login_provider: "google" | "github";
  identifier: string;
  identity_key: string;
  is_backend_approved: boolean;
  assignment: StudyAppAssignment | null;
}

export interface LLMAssignmentsUsersResponse {
  users: LLMAssignmentUserItem[];
  provider_models: Record<UserSettingsProvider, string[]>;
}

export interface LLMMyAssignmentResponse {
  login_provider: "google" | "github";
  identifier: string;
  identity_key: string;
  is_backend_approved: boolean;
  assignment: StudyAppAssignment | null;
  provider_models: Record<UserSettingsProvider, string[]>;
}

/* ── Chat Follow-Up Types ────────────────────────────────── */

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ChatFollowUpRequest {
  word: string;
  context_question: string;
  context_answer: string;
  topic_id?: string;
  topic_title?: string;
  topic_track?: string;
  section_title?: string;
  mode?: "study" | "quiz";
  response_detail?: ResponseDetail;
  preferred_language?: string;
  requires_programming?: boolean;
  user_message: string;
  history: ChatMessage[];
  conversation_id?: string;
  use_memory?: boolean;
  llm_config?: LLMConfig;
}

export interface ChatFollowUpResponse {
  reply: string;
  provider_used: string;
  model_used: string;
}

/* ── Quiz Types ──────────────────────────────────────────── */

export type QuizQuestionType = "mcq" | "true_false";

export interface QuizChoice {
  label: string;
  text: string;
}

export interface QuizDistractorRationale {
  label: string;
  rationale: string;
}

export interface QuizQuestion {
  question: string;
  type: QuizQuestionType;
  choices: QuizChoice[];
  correct_answer: string;
  explanation: string;
  difficulty: string;
  topic_id: string;
}

export interface QuizQuestionV2 {
  question_id: string;
  question: string;
  type: QuizQuestionType;
  choices: QuizChoice[];
  correct_answer: string;
  explanation: string;
  difficulty: string;
  topic_id: string;
  source_quote: string;
  reasoning_summary: string;
  learning_objective: string;
  expected_answer: string;
  distractor_rationales: QuizDistractorRationale[];
}

export interface GenerateQuizRequest {
  topic_ids: string[];
  count: number;
  question_types: QuizQuestionType[];
  difficulty?: string;
  level?: GenerationLevel | null;
  response_detail?: ResponseDetail;
  preferred_language?: string;
  llm_config?: LLMConfig;
  mode?: QuizMode;
  time_limit_seconds?: number | null;
  target_objectives?: string[];
}

export interface TopicPreferencesResponse {
  topic_id: string;
  response_detail: ResponseDetail;
  preferred_language: string;
  requires_programming: boolean;
  language_options: string[];
}

export interface TopicPreferencesUpdateRequest {
  response_detail?: ResponseDetail;
  preferred_language?: string;
}

export interface GenerateQuizResponse {
  questions: QuizQuestion[];
  topics_used: string[];
  provider_used: string;
  model_used: string;
  /** Level auto-resolved from the learner's history; empty when pinned. */
  resolved_level?: string;
}

export interface GenerateQuizV2Response {
  questions: QuizQuestionV2[];
  topics_used: string[];
  provider_used: string;
  model_used: string;
  retries_used: number;
  malformed_items_dropped: number;
  degraded: boolean;
  requested_count: number;
  returned_count: number;
  /** Wire identifier of the prompt contract: "<prompt_name>@<version>". */
  generation_version: string;
  /** Level auto-resolved from the learner's history; empty when pinned. */
  resolved_level?: string;
}

export type QuizMode = "practice" | "exam";

export type LearningMode = "study" | "quiz" | "exam";

export interface LearningAttemptRequest {
  question_id: string;
  topic_id: string;
  user_answer: string;
  is_correct: boolean;
  confidence: number;
  response_time_ms: number;
  mode: LearningMode;
  learning_objective?: string;
  // Optional context the backend uses to classify a wrong answer into a
  // tagged error pattern. Omitted by older clients; the backend then
  // classifies on the answer alone.
  question_text?: string;
  correct_answer?: string;
  objective?: string;
  level?: "junior" | "mid" | "senior";
}

export interface LearningAttemptResponse {
  attempt_id: number;
  topic_id: string;
  question_id: string;
  state: string;
  due_at: string;
  lapses: number;
  leech: boolean;
}

export interface ReviewQueueItem {
  topic_id: string;
  question_id: string;
  due_at: string;
  mastery_score: number;
  last_confidence: number;
  review_bucket: number;
  attempts: number;
  state?: string;
  lapses?: number;
  suspended?: number;
  leech?: boolean;
}

export interface ReviewQueueResponse {
  items: ReviewQueueItem[];
  total_due: number;
}

export interface WeakAreaItem {
  topic_id: string;
  attempts: number;
  accuracy: number;
  avg_confidence: number;
  mastery_score: number;
  due_count: number;
}

export interface WeakAreasResponse {
  weak_areas: WeakAreaItem[];
}

export interface TopicMasteryItem {
  topic_id: string;
  mastery_score: number;
  attempts: number;
  accuracy: number;
  due_count: number;
}

export interface TopicMasteryResponse {
  topics: TopicMasteryItem[];
}

export interface ProgressQuestion {
  question_id?: string;
  question: string;
  difficulty?: string;
  revealed?: boolean;
  is_correct?: boolean | null;
  confidence?: number;
}

export interface SaveProgressPayload {
  topic_title?: string;
  questions: ProgressQuestion[];
  sections?: string[];
  preferred_language?: string;
}

export interface TopicProgressDocument {
  user_id: string;
  topic_id: string;
  topic_title: string;
  summary_text: string;
  summary_status: "empty" | "pending" | "ready" | "failed" | string;
  summary_error: string;
  sections: string[];
  attempt_stats: Record<string, unknown>;
  preferred_language: string;
  question_count: number;
  revision: number;
  provider_used: string;
  model_used: string;
  generation_source: string;
  created_at: string;
  updated_at: string;
  questions_asked: string[];
}

export interface TopicProgressListResponse {
  topics: TopicProgressDocument[];
  total: number;
}

export interface LearnerProfile {
  target_role: string;
  target_date: string;
  weekly_minutes: number;
  preferred_session_minutes: number;
  current_level: InterviewLevel;
  target_level: InterviewLevel;
  primary_track: LearningTrack;
  focus_topic_ids: string[];
  target_companies: string[];
  preferred_modalities: Array<"study" | "quiz" | "interview" | "voice">;
  confidence_by_track: Partial<Record<LearningTrack, number>>;
  created_at: string;
  updated_at: string;
  diagnostic_updated_at: string;
}

export interface LearnerProfileUpdateRequest {
  target_role?: string;
  target_date?: string;
  weekly_minutes?: number;
  preferred_session_minutes?: number;
  current_level?: InterviewLevel;
  target_level?: InterviewLevel;
  primary_track?: LearningTrack;
  focus_topic_ids?: string[];
  target_companies?: string[];
  preferred_modalities?: Array<"study" | "quiz" | "interview" | "voice">;
  confidence_by_track?: Partial<Record<LearningTrack, number>>;
}

export interface CompetencyScore {
  competency_id: string;
  competency_type: "topic" | "track" | "interview_dimension" | string;
  label: string;
  track: string;
  score: number;
  confidence_gap: number;
  uncertainty: number;
  evidence_count: number;
  priority: number;
  source: string;
  metadata: Record<string, unknown>;
  updated_at: string;
}

export interface ProfileDiagnosticResponse {
  generated_at: string;
  profile: LearnerProfile;
  readiness_score: number;
  strongest_competencies: string[];
  urgent_competencies: string[];
  competencies: CompetencyScore[];
}

export interface NextObjectiveItem {
  topic_id: string;
  topic_title: string;
  learning_objective: string;
  attempts: number;
  correct_attempts: number;
  accuracy: number;
  uncertainty: number;
  priority: number;
}

export interface NextObjectivesResponse {
  objectives: NextObjectiveItem[];
}

export type RecommendationType =
  | "review"
  | "study"
  | "quiz"
  | "interview"
  | "voice";

export interface RecommendationItem {
  recommendation_id: string;
  recommendation_type: RecommendationType;
  topic_id: string;
  title: string;
  reason: string;
  estimated_minutes: number;
  cta_route: string;
  priority: number;
  reason_codes: string[];
  track: string;
}

export interface RecommendationsResponse {
  generated_at: string;
  profile: LearnerProfile;
  days_until_target: number | null;
  items: RecommendationItem[];
}

export type StudyPlanTaskType =
  | "review"
  | "topic_study"
  | "quiz"
  | "interview";

export interface StudyPlanTask {
  task_type: StudyPlanTaskType;
  topic_id: string;
  title: string;
  reason: string;
  estimated_minutes: number;
  cta_route: string;
  // Appended for the commitment device: stable identity across plan
  // regeneration plus the persisted completion state.
  task_key?: string;
  completed?: boolean;
}

export interface StudyPlanDay {
  day_index: number;
  label: string;
  date: string;
  tasks: StudyPlanTask[];
}

export interface StudyPlanResponse {
  generated_at: string;
  days: number;
  daily_items: number;
  total_tasks: number;
  days_plan: StudyPlanDay[];
  // Appended for the commitment device: streak/daily-goal context and
  // the completed/pending split for the scheduled tasks.
  commitment?: PlanCommitmentSummary;
}

export interface StudyPlanFromJDResponse extends StudyPlanResponse {
  mapped_topic_ids: string[];
  unmapped_focus_areas: string[];
  focus_topic_ids: string[];
}

/* ── Mock Interview Types ────────────────────────────────── */

export interface InterviewRubricScore {
  technical_accuracy: number;
  reasoning_depth: number;
  communication_clarity: number;
  completeness: number;
  confidence_signal: number;
  overall: number;
  degraded?: boolean;
}

export interface InterviewRubricAverages {
  technical_accuracy: number;
  reasoning_depth: number;
  communication_clarity: number;
  completeness: number;
  confidence_signal: number;
  overall: number;
}

export interface InterviewSession {
  session_id: string;
  track: LearningTrack;
  level: InterviewLevel;
  interview_type: InterviewType;
  turn_count: number;
  turns_completed: number;
  status: "active" | "completed";
  target_role: string;
  interviewer_style: InterviewerStyle;
  feedback_mode: FeedbackMode;
  focus_areas: string[];
  created_at: string;
  updated_at: string;
  current_question: string;
  report_ready: boolean;
}

export interface InterviewTurn {
  session_id: string;
  turn_index: number;
  question: string;
  user_answer: string;
  rubric: InterviewRubricScore;
  strengths: string[];
  improvements: string[];
  follow_up_note: string;
  response_time_ms: number;
  created_at: string;
  degraded?: boolean;
  competency_focus?: string;
  expected_signals?: string[];
  /** Wire identifier of the prompt contract: "<prompt_name>@<version>". */
  generation_version?: string;
}

export interface InterviewReport {
  session_id: string;
  overall_score: number;
  readiness_label: string;
  completed_turns: number;
  rubric_averages: InterviewRubricAverages;
  weak_competencies: string[];
  strengths: string[];
  recommended_topic_ids: string[];
  next_steps: string[];
  summary: string;
  created_at: string;
  updated_at: string;
}

export interface CreateInterviewSessionRequest {
  track: LearningTrack;
  level: InterviewLevel;
  interview_type: InterviewType;
  turn_count: number;
  target_role: string;
  interviewer_style?: InterviewerStyle;
  feedback_mode?: FeedbackMode;
  job_description_text: string;
  resume_summary_text: string;
  focus_areas: string[];
  llm_config?: LLMConfig;
}

export interface SubmitInterviewAnswerRequest {
  user_answer: string;
  response_time_ms: number;
  /** Mirrors `SubmitInterviewAnswerRequestWithHints` on the backend. */
  question_id?: string;
  hint_level?: number;
  llm_config?: LLMConfig;
}

export interface NextInterviewQuestionRequest {
  llm_config?: LLMConfig;
}

export interface InterviewSessionResponse {
  session: InterviewSession;
  turns: InterviewTurn[];
}

export interface InterviewTurnResponse {
  session: InterviewSession;
  turn: InterviewTurn;
  report_ready: boolean;
  degraded?: boolean;
}

export interface InterviewQuestionResponse {
  session_id: string;
  turn_index: number;
  question: string;
  competency_focus: string;
  expected_signals: string[];
}

export interface InterviewReportResponse {
  session: InterviewSession;
  report: InterviewReport;
}

export interface InterviewSessionsListResponse {
  sessions: InterviewSession[];
  total: number;
}

export interface InterviewStatsResponse {
  total_sessions: number;
  completed_sessions: number;
  interview_readiness_score: number;
}

export interface InterviewTrendPoint {
  session_id: string;
  completed_at: string;
  overall_score: number;
  rubric_averages: InterviewRubricAverages;
  track: LearningTrack;
  level: InterviewLevel;
  interview_type: InterviewType;
  readiness_label: string;
}

export interface InterviewTrendsSummary {
  latest_score: number;
  previous_score: number;
  delta: number;
  session_count: number;
}

export interface InterviewTrendsResponse {
  points: InterviewTrendPoint[];
  summary: InterviewTrendsSummary;
}

export interface InterviewStreamStartEvent {
  type: "start";
  stage: string;
  message: string;
  session_id?: string;
}

export interface InterviewStreamProgressEvent {
  type: "progress";
  stage: string;
  message: string;
  elapsed_seconds: number;
  session_id?: string;
}

export interface InterviewStreamErrorEvent {
  type: "error";
  code:
    | "llm_service_approval_required"
    | "study_app_llm_not_assigned"
    | "personal_credential_required"
    | "generation_failed";
  message: string;
}

export interface InterviewSessionStreamDoneEvent
  extends InterviewSessionResponse {
  type: "done";
}

export interface InterviewQuestionStreamDoneEvent
  extends InterviewQuestionResponse {
  type: "done";
}

export interface InterviewTurnStreamDoneEvent extends InterviewTurnResponse {
  type: "done";
}

export type InterviewSessionStreamEvent =
  | InterviewStreamStartEvent
  | InterviewStreamProgressEvent
  | InterviewSessionStreamDoneEvent
  | InterviewStreamErrorEvent;

export type InterviewQuestionStreamEvent =
  | InterviewStreamStartEvent
  | InterviewStreamProgressEvent
  | InterviewQuestionStreamDoneEvent
  | InterviewStreamErrorEvent;

export type InterviewTurnStreamEvent =
  | InterviewStreamStartEvent
  | InterviewStreamProgressEvent
  | InterviewTurnStreamDoneEvent
  | InterviewStreamErrorEvent;

export interface InterviewSessionStreamHandlers {
  onStart?: (event: InterviewStreamStartEvent) => void;
  onProgress?: (event: InterviewStreamProgressEvent) => void;
  onDone?: (event: InterviewSessionStreamDoneEvent) => void;
  onError?: (event: InterviewStreamErrorEvent) => void;
}

export interface InterviewQuestionStreamHandlers {
  onStart?: (event: InterviewStreamStartEvent) => void;
  onProgress?: (event: InterviewStreamProgressEvent) => void;
  onDone?: (event: InterviewQuestionStreamDoneEvent) => void;
  onError?: (event: InterviewStreamErrorEvent) => void;
}

export interface InterviewTurnStreamHandlers {
  onStart?: (event: InterviewStreamStartEvent) => void;
  onProgress?: (event: InterviewStreamProgressEvent) => void;
  onDone?: (event: InterviewTurnStreamDoneEvent) => void;
  onError?: (event: InterviewStreamErrorEvent) => void;
}

/* ── Ollama Types ────────────────────────────────────────── */

export interface OllamaModelInfo {
  name: string;
  size: string;
  modified_at: string;
}

export interface OllamaModelsResponse {
  connected: boolean;
  downloaded_models: OllamaModelInfo[];
  cloud_models: string[];
}

export interface OllamaTestResponse {
  connected: boolean;
  version: string;
}

/* ── Voice Types ─────────────────────────────────────────── */

export type VoiceTier = "browser" | "cloud";

export interface VoiceConfig {
  enabled: boolean;
  available_tiers: VoiceTier[];
  default_tier: VoiceTier;
  user_tier: VoiceTier;
  stt_provider: string;
  tts_provider: string;
}

export type VoiceSessionType = "chat" | "interview" | "qa";

export interface VoiceLatency {
  stt_ms: number;
  llm_ms: number;
  tts_ms: number;
  total_ms: number;
}

/** A streamed TTS audio chunk (or a complete utterance). */
export interface VoiceAudioMessage {
  type: "audio";
  audio: string;
  text?: string;
  /** True on the terminal frame of a streamed synthesis. */
  final?: boolean;
  streamed?: boolean;
}

/** Messages FROM the server over WebSocket */
export type VoiceServerMessage =
  | { type: "ready"; session_id: string; tier: VoiceTier }
  | { type: "transcript"; text: string; final: boolean }
  | { type: "response"; text: string; audio: string; latency: VoiceLatency }
  | VoiceAudioMessage
  | { type: "stopped"; session_id: string }
  | { type: "error"; message: string }
  | VoiceInterviewReadyEvent
  | VoiceInterviewResponseEvent
  | VoiceInterviewCompletedEvent;

/** Messages TO the server over WebSocket */
export type VoiceClientMessage =
  | {
      type: "start";
      tier: VoiceTier;
      session_type: VoiceSessionType;
      session_id?: string;
      llm_config?: { provider: string; model: string };
    }
  | {
      type: "audio";
      data: string;
      mime: string;
      /** Mic-start → mic-stop duration of the spoken turn. */
      response_time_ms?: number;
    }
  | { type: "text"; content: string; speak?: boolean }
  | { type: "synthesize"; text: string; stream?: boolean }
  | { type: "interrupt" }
  | { type: "stop" }
  | VoiceInterviewStartMessage;

// ── FSRS Spaced Repetition ──────────────────────────
export type LearningReviewRating = "again" | "hard" | "good" | "easy";

export type LearningReviewSourceType =
  | "question"
  | "flashcard"
  | "interview"
  | "exam";

export interface LearningReviewRequest {
  card_id: string;
  topic_id: string;
  rating: LearningReviewRating;
  response_time_ms?: number;
  source_type?: LearningReviewSourceType;
}

export interface FSRSCardResponse {
  card_id: string;
  topic_id: string;
  source_type: string;
  state: string;
  stability: number | null;
  difficulty: number | null;
  due_at: string;
  last_review_at: string | null;
  reps: number;
  lapses: number;
  scheduled_days: number;
  elapsed_days: number;
  suspended: number;
  created_at: string;
  updated_at: string;
}

export interface FSRSReviewLogResponse {
  id: number;
  card_id: string;
  rating: string;
  state: string;
  review_duration_ms: number;
  scheduled_days: number | null;
  elapsed_days: number | null;
  created_at: string;
}

export interface LearningReviewResponse {
  card: FSRSCardResponse;
  log: FSRSReviewLogResponse;
  leech: boolean;
}

export interface ForecastDayItem {
  date: string;
  count: number;
}

export interface ForecastResponse {
  due_counts: ForecastDayItem[];
  total_due: number;
}

export interface CalibrationResponse {
  eligible_reviews: number;
  successful_reviews: number;
  true_retention: number;
  target_band_low: number;
  target_band_high: number;
  within_band: boolean;
  good_rating_pct: number;
  low_signal: boolean;
}

/* ── Documents + RAG Chat Types ────────────────────── */

export type DocumentStatus = "uploaded" | "processing" | "ready" | "failed";

export interface DocumentUploadResponse {
  document_id: string;
  status: string;
}

export interface DocumentDetail {
  document_id: string;
  filename: string;
  mime_type: string;
  title: string;
  status: DocumentStatus;
  error: string;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentListResponse {
  documents: DocumentDetail[];
}

export interface Citation {
  document_id: string;
  chunk_index: number;
  quote: string;
}

export interface ChatAskRequest {
  message: string;
  document_ids?: string[];
  topic_id?: string;
  conversation_id?: string;
  llm_config?: LLMConfig;
}

export interface ChatAskResponse {
  answer: string;
  citations: Citation[];
  conversation_id: string;
}

/* ── Flashcard Decks + Anki Interop ────────── */

export interface DeckCreateRequest {
  name: string;
  description?: string;
}

export interface DeckUpdateRequest {
  name: string;
  description?: string;
}

export interface DeckResponse {
  deck_id: string;
  name: string;
  description: string;
  card_count: number;
  due_count: number;
  created_at: string;
  updated_at: string;
}

export interface DeckListResponse {
  decks: DeckResponse[];
}

export interface CardCreateRequest {
  front: string;
  back: string;
  tags?: string[];
}

export interface CardUpdateRequest {
  front: string;
  back: string;
  tags?: string[];
}

export interface FSRSCardState {
  state: string;
  stability: number | null;
  difficulty: number | null;
  due_at: string;
  last_review_at: string | null;
  reps: number;
  lapses: number;
  scheduled_days: number;
  elapsed_days: number;
  suspended: number;
}

export interface FlashcardResponse {
  card_id: string;
  deck_id: string;
  front: string;
  back: string;
  source_ref: string;
  tags: string[];
  fsrs_card_id: string;
  suspended: number;
  created_at: string;
  updated_at: string;
  fsrs: FSRSCardState | null;
}

export interface FlashcardListResponse {
  cards: FlashcardResponse[];
  total: number;
}

export type GenerateCardsSourceType = "topic" | "section" | "document";

export interface GenerateCardsRequest {
  source_type: GenerateCardsSourceType;
  topic_id?: string;
  section_title?: string;
  document_id?: string;
  count: number;
  llm_config?: LLMConfig;
}

export interface GenerateCardsResponse {
  job_id: string;
  status: string;
}

export interface GeneratedCardItem {
  card_id: string;
  front: string;
  back: string;
  source_section: string;
  source_quote: string;
}

export interface GenerateCardsJobResponse {
  job_id: string;
  status: string;
  cards: GeneratedCardItem[];
  retries_used: number;
  malformed_items_dropped: number;
  error: string;
}

export interface ImportDeckResponse {
  deck_id: string;
  deck_name: string;
  imported: number;
  skipped_duplicates: number;
  errors: string[];
}

export interface FindDuplicatesRequest {
  deck_id?: string;
  threshold?: number;
}

export interface DuplicateCardRef {
  card_id: string;
  deck_id: string;
  front: string;
}

export interface DuplicatePair {
  card_a: DuplicateCardRef;
  card_b: DuplicateCardRef;
  similarity: number;
  jaccard: number;
  cosine: number | null;
}

export interface FindDuplicatesResponse {
  pairs: DuplicatePair[];
  threshold: number;
}

export interface DeckReviewRequest {
  card_id: string;
  rating: LearningReviewRating;
  response_time_ms?: number;
}

export interface DeckReviewResponse {
  card: FlashcardResponse;
  log: FSRSReviewLogResponse;
  leech: boolean;
}

export interface StudySessionResponse {
  deck_id: string;
  cards: FlashcardResponse[];
  total_due: number;
}
/* ── Interview Personalization ────────────────────── */

export interface ResumeSkillProfile {
  user_id: string;
  skills: string[];
  projects: string[];
  experience_years: number | null;
  roles: string[];
  strengths: string[];
  weak_spots: string[];
  raw_text_hash: string;
  updated_at: string;
}

export interface ResumeUploadResponse {
  profile: ResumeSkillProfile;
  source: string;
}

export interface JDAnalysisResponse {
  matched: string[];
  gaps: string[];
  weak_spots: string[];
  likely_followups: string[];
  recommended_focus_areas: string[];
}

export interface CompanyPackInfo {
  company: string;
  track: string;
  style_config: Record<string, unknown>;
  updated_at: string;
}

export interface CompanyPacksResponse {
  packs: CompanyPackInfo[];
}

export interface HintRequest {
  question_text?: string;
  answer_context?: string;
}

export interface HintResponse {
  question_id: string;
  level: number;
  hint: string;
  hints_used: number;
  hints_remaining: number;
}

export interface StarStory {
  story_id: string;
  title: string;
  situation: string;
  task: string;
  action: string;
  result: string;
  tags: string[];
  created_at: string;
  updated_at: string;
}

export interface StarStoryCreateRequest {
  title: string;
  situation: string;
  task: string;
  action: string;
  result: string;
  tags?: string[];
}

export interface StarStoryUpdateRequest {
  title?: string;
  situation?: string;
  task?: string;
  action?: string;
  result?: string;
  tags?: string[];
}

export interface StarStoryListResponse {
  stories: StarStory[];
  total: number;
}

export interface StarStorySuggestionsResponse {
  stories: StarStory[];
}

export interface CreateInterviewSessionRequestExtended
  extends CreateInterviewSessionRequest {
  company?: string;
  resume_profile?: boolean;
  jd_text?: string;
}

export interface SubmitInterviewAnswerRequestWithHints
  extends SubmitInterviewAnswerRequest {
  hint_level?: number;
  question_id?: string;
}

export interface InterviewRubricScoreExtended extends InterviewRubricScore {
  independent_reasoning: number | null;
}

export interface InterviewTurnExtended extends InterviewTurn {
  rubric: InterviewRubricScoreExtended;
}

export interface InterviewTurnResponseExtended extends Omit<InterviewTurnResponse, "turn"> {
  turn: InterviewTurnExtended;
}

export interface InterviewSessionResponseExtended
  extends Omit<InterviewSessionResponse, "turns"> {
  turns: InterviewTurnExtended[];
}

// ── Voice interview WebSocket ──────────────────────

export interface VoiceInterviewReadyEvent {
  type: "interview_ready";
  session_id: string;
  question: string;
  competency_focus: string;
  expected_signals: string[];
  audio: string;
  turn_count: number;
}

export interface VoiceInterviewResponseEvent {
  type: "interview_response";
  text: string;
  audio: string;
  rubric: InterviewRubricScoreExtended | null;
  degraded: boolean;
  completed: boolean;
  /** Mic-start → mic-stop duration of the spoken answer. */
  response_time_ms?: number;
  latency: VoiceLatency;
}

export interface VoiceInterviewCompletedEvent {
  type: "interview_completed";
  session_id: string;
  report: InterviewReport;
}

export type VoiceInterviewStreamEvent =
  | { type: "transcript"; text: string; final: boolean }
  | VoiceInterviewReadyEvent
  | VoiceInterviewResponseEvent
  | VoiceInterviewCompletedEvent
  | { type: "error"; message: string }
  | { type: "stopped"; session_id: string };

export interface VoiceInterviewStartMessage {
  type: "interview_start";
  config: CreateInterviewSessionRequestExtended;
}

// ── Exams (STUDY_ENABLE_EXAMS_V1) ──────────

export interface ExamSourceRequest {
  topic_ids: string[];
  deck_ids: string[];
  weak_areas: boolean;
}

export interface ExamCreateRequest {
  title: string;
  source?: ExamSourceRequest;
  question_count: number;
  duration_minutes: number;
  question_types: string[];
}

export interface ExamQuestion {
  question_ref: string;
  type: "mcq" | "written";
  question_text: string;
  topic_id: string;
  options: string[];
  correct_answer: string | null;
  expected_answer: string;
  source: string;
}

export interface ExamCreateResponse {
  exam_id: string;
  title: string;
  status: string;
  question_count: number;
  duration_minutes: number;
  questions: ExamQuestion[];
  created_at: string;
}

export interface ExamStartResponse {
  exam_id: string;
  started_at: string;
  duration_minutes: number;
  questions: ExamQuestion[];
}

export interface ExamAnswerRequest {
  question_ref: string;
  answer_text: string;
  time_ms: number;
}

export interface ExamSubmitRequest {
  answers: ExamAnswerRequest[];
}

export interface ExamQuestionResult {
  question_ref: string;
  type: string;
  is_correct: boolean | null;
  score: number;
  graded_by: string;
  rubric: Record<string, unknown> | null;
  feedback: string;
}

export interface ExamSubmitResponse {
  exam_id: string;
  score: number;
  passed: boolean;
  time_exceeded: boolean;
  per_question: ExamQuestionResult[];
  completed_at: string;
}

export interface ExamRemarkResponse {
  exam_id: string;
  original_score: number;
  new_score: number;
  diff: number;
  changed: ExamQuestionResult[];
}

export interface ExamSummaryItem {
  exam_id: string;
  title: string;
  status: string;
  question_count: number;
  duration_minutes: number;
  score: number | null;
  passed: boolean | null;
  time_exceeded: boolean;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
}

export interface ExamListResponse {
  exams: ExamSummaryItem[];
  total: number;
}

export interface ExamDetailResponse {
  exam_id: string;
  title: string;
  status: string;
  question_count: number;
  duration_minutes: number;
  score: number | null;
  passed: boolean | null;
  time_exceeded: boolean;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  questions: ExamQuestion[];
  results: ExamQuestionResult[];
}

// ── Gamification (STUDY_ENABLE_GAMIFICATION_V1) ──

export interface GamificationSummaryResponse {
  total_xp: number;
  level: number;
  xp_progress: number;
  current_streak: number;
  longest_streak: number;
  daily_goal: number;
  today_progress: number;
  badges: string[];
}

export interface GamificationGoalUpdateRequest {
  daily_goal: number;
}

export interface GamificationGoalResponse {
  daily_goal: number;
}

// ── Analytics (read-only) ──────────────────

export interface HeatmapDay {
  date: string;
  count: number;
  types: Record<string, number>;
}

export interface HeatmapResponse {
  days: HeatmapDay[];
  weeks: number;
}

export interface RetentionBucket {
  bucket: string;
  reviews: number;
  successful: number;
  recall_rate: number;
}

export interface RetentionResponse {
  buckets: RetentionBucket[];
}

export interface MasteryPoint {
  date: string;
  mastery: number;
}

export interface MasteryTopicCurve {
  topic_id: string;
  points: MasteryPoint[];
}

export interface MasteryCurveResponse {
  points: MasteryPoint[];
  topics: MasteryTopicCurve[];
}

// ── Placement onboarding (adaptive cold-start) ──

export interface PlacementQuestion {
  question_id: string;
  question: string;
  options: string[];
  level: InterviewLevel;
  topic_id: string;
  topic_title: string;
  concept: string;
  source: string;
}

export interface PlacementStartRequest {
  track: LearningTrack;
  target_role?: string;
  daily_goal?: number;
}

export interface PlacementStartResponse {
  session_id: string;
  track: LearningTrack;
  status: string;
  level: InterviewLevel;
  step_index: number;
  max_steps: number;
  question: PlacementQuestion | null;
}

export interface PlacementAnswerRequest {
  session_id: string;
  question_id: string;
  selected_answer: string;
  response_time_ms?: number;
}

export interface PlacementAnswerResponse {
  session_id: string;
  status: string;
  level: InterviewLevel;
  step_index: number;
  max_steps: number;
  is_correct: boolean;
  correct_answer: string;
  explanation: string;
  complete: boolean;
  question: PlacementQuestion | null;
}

export interface PlacementFinishRequest {
  session_id: string;
}

export interface PlacementWeakObjective {
  topic_id: string;
  topic_title: string;
  objective: string;
  level: InterviewLevel;
}

export interface PlacementFinishResponse {
  session_id: string;
  track: LearningTrack;
  derived_level: InterviewLevel;
  per_track_levels: Record<string, string>;
  steps_taken: number;
  weak_objectives: PlacementWeakObjective[];
  level_path: string[];
  level_stats: Record<string, { correct: number; answered: number }>;
  profile: LearnerProfile | null;
}

export interface PlacementStatusResponse {
  completed: boolean;
  completed_at: string;
  track: string;
  derived_level: string;
  steps_taken: number;
}

/* ── Plan commitment (study plan as a commitment device) ─────── */

export interface PlanTaskItem {
  task_key: string;
  task_date: string;
  task_type: StudyPlanTaskType;
  topic_id: string;
  title: string;
  reason: string;
  estimated_minutes: number;
  cta_route: string;
  completed: boolean;
  completed_at: string | null;
}

export interface PlanTaskListResponse {
  items: PlanTaskItem[];
  total: number;
}

export interface PlanCommitmentSummary {
  /** Daily learning-event goal from the gamification store. */
  daily_goal: number;
  today_progress: number;
  current_streak: number;
  longest_streak: number;
  /** Active yesterday with nothing logged today — the streak survives only if the learner acts today. */
  streak_at_risk: boolean;
  /** A full day or more was missed while the learner had earlier history. */
  streak_lapsed: boolean;
  /** Missed days: the daily item count was halved to a restart-sized commitment. */
  behind: boolean;
  /** Behind schedule or short of today's goal — surfaced as a catch-up prompt. */
  catch_up: boolean;
  requested_daily_items: number;
  effective_daily_items: number;
  completed_tasks: number;
  pending_tasks: number;
}

/* ── Highlight Deep Action Types ───────────────────────────── */

export type HighlightAction =
  | "explain"
  | "flashcard"
  | "review"
  | "interview_angle";

export interface ChatHighlightActionRequest {
  action: HighlightAction;
  word: string;
  context_question: string;
  context_answer: string;
  source_section?: string;
  source_quote?: string;
  topic_id?: string;
  topic_title?: string;
  topic_track?: string;
  section_title?: string;
  mode?: "study" | "quiz";
  response_detail?: ResponseDetail;
  preferred_language?: string;
  requires_programming?: boolean;
  user_message?: string;
  history: ChatMessage[];
  conversation_id?: string;
  use_memory?: boolean;
  deck_id?: string;
  llm_config?: LLMConfig;
}

export interface ChatHighlightActionResponse {
  action: string;
  reply: string;
  provider_used: string;
  model_used: string;
  card_id: string;
  deck_id: string;
  deck_name: string;
  due_at: string;
  source_section: string;
  source_quote: string;
}

/* ── Readiness per role/company ─────────────────────────────── */

/** One weighted slice of a readiness score (a track or competency). */
export interface ReadinessWeightRow {
  kind: string;
  id: string;
  label: string;
  weight: number;
  score: number;
  evidence_count: number;
  contribution: number;
  gap_points: number;
}

/** Evidence kinds a readiness gap can cite. */
export type ReadinessEvidenceKind =
  | "topic"
  | "interview_competency"
  | "error_pattern";

/** One stored-evidence reference behind a readiness gap. */
export interface ReadinessGapEvidence {
  kind: ReadinessEvidenceKind | string;
  ref: string;
  label: string;
  /** Present for scored evidence; `null` for count-only references. */
  score?: number | null;
  count: number;
  detail: string;
}

/** A weighted gap that still holds readiness points back. */
export interface ReadinessGapDimension {
  kind: string;
  id: string;
  label: string;
  weight: number;
  score: number;
  evidence_count: number;
  gap_points: number;
  evidence: ReadinessGapEvidence[];
}

/** Count of the stored evidence the readiness blend consumed. */
export interface RoleReadinessEvidence {
  topic_reviews: number;
  interview_reports: number;
  interview_competency_reviews: number;
  error_patterns: number;
}

/** Weighted readiness for the learner's target role. */
export interface RoleReadiness {
  target_role: string;
  role_id: string;
  role_label: string;
  match_source: string;
  readiness: number;
  readiness_label: string;
  track_weights: Record<string, number>;
  competency_weights: Record<string, number>;
  track_breakdown: ReadinessWeightRow[];
  competency_breakdown: ReadinessWeightRow[];
  gap_dimensions: ReadinessGapDimension[];
  evidence: RoleReadinessEvidence;
}

/** One row of the ranked best-fit role list. */
export interface BestFitRole {
  role_id: string;
  role_label: string;
  readiness: number;
  readiness_label: string;
  is_target: boolean;
}

/** Fit verdict for one company in the learner's target list. */
export interface CompanyReadinessEntry {
  company: string;
  company_key: string;
  company_label: string;
  match_source: string;
  fit: number;
  fit_label: string;
  bar: number;
  clears_bar: boolean;
  track_weights: Record<string, number>;
  competency_weights: Record<string, number>;
  gap_dimensions: ReadinessGapDimension[];
}

/** Response of `GET /api/learning/readiness`. */
export interface RoleReadinessResponse {
  generated_at: string;
  profile: LearnerProfile;
  role: RoleReadiness;
  best_fit_roles: BestFitRole[];
  /** Target companies ranked by fit, best first. */
  companies: CompanyReadinessEntry[];
}

// ── Learning journeys (study reader, issue #7) ───────────────

export type JourneyStatus = "active" | "archived" | "completed";
export type JourneySourceType = "static_topic" | "custom_topic";
export type JourneyObjectiveStatus = "pending" | "in_progress" | "completed" | "retired";
export type JourneySlotStatus = "reserved" | "accepted" | "rejected";
export type JourneyBatchStatus = "planned" | "generating" | "partial" | "completed" | "failed";

export interface JourneySummary {
  id: string;
  title: string;
  goal: string;
  source_type: JourneySourceType;
  source_topic_id: string;
  track: string;
  level: string;
  status: JourneyStatus;
  plan_version: number;
  objective_count: number;
  batch_count: number;
  created_at: string;
  updated_at: string;
}

export interface JourneyObjective {
  id: string;
  module_id: string;
  position: number;
  title: string;
  kind: string;
  source_section: string;
  status: JourneyObjectiveStatus;
}

export interface JourneyModule {
  id: string;
  phase_id: string;
  position: number;
  title: string;
  description: string;
  objectives: JourneyObjective[];
}

export interface JourneyPhase {
  id: string;
  position: number;
  title: string;
  description: string;
  modules: JourneyModule[];
}

export interface JourneyDetail extends JourneySummary {
  phases: JourneyPhase[];
}

export interface JourneyBatch {
  id: string;
  journey_id: string;
  batch_number: number;
  idempotency_key: string;
  plan_version: number;
  prompt_version: string;
  model_version: string;
  schema_version: string;
  status: JourneyBatchStatus;
  accepted_count: number;
  rejected_count: number;
  created_at: string;
  updated_at: string;
}

export interface JourneyQuestionSlot {
  id: string;
  batch_id: string;
  position: number;
  objective_id: string;
  objective_title: string;
  question_ref: string;
  status: JourneySlotStatus;
}

/**
 * Persisted generator payload for one accepted journey question slot, as
 * stored by the generation funnel and served by
 * GET /journeys/{id}/questions/{slotId} (issue #15 reader content).
 * Fields beyond the question text are optional because older payloads and
 * non-V2 generators may omit them.
 */
export interface JourneyQuestionContent {
  question: string;
  answer?: string;
  difficulty?: "easy" | "medium" | "hard";
  learning_objective?: string;
  source_section?: string;
  source_quote?: string;
  reasoning_summary?: string;
}

export interface JourneyQuestionContentResponse {
  api_version: string;
  slot: JourneyQuestionSlot;
  question: JourneyQuestionContent | null;
}

export interface ReaderCheckpoint {
  last_batch_id: string;
  last_question_id: string;
  last_section_id: string;
  scroll_offset: number;
  revision: number;
  updated_at: string;
}

export interface ReaderStateResponse {
  api_version: string;
  journey_id: string;
  checkpoint: ReaderCheckpoint;
  latest_batch: JourneyBatch | null;
  questions: JourneyQuestionSlot[];
}

export interface CheckpointUpdateRequest {
  expected_revision: number;
  mutation_id: string;
  last_batch_id?: string;
  last_question_id?: string;
  last_section_id?: string;
  scroll_offset?: number;
}

export interface CheckpointResponse {
  api_version: string;
  checkpoint: ReaderCheckpoint;
}

// ---------------------------------------------------------------------------
// READER MODE + JOURNEY PROGRESS TYPES (issue #13, mirrors backend
// app/schemas/journeys.py from the journey progress work)
// ---------------------------------------------------------------------------

export type ReaderMode = "study" | "practice" | "review" | "interview";

export type AttemptOutcome = "correct" | "incorrect" | "skipped";

export interface QuestionState {
  slot_id: string;
  viewed: boolean;
  studied: boolean;
  practiced: boolean;
  mastered: boolean;
  completed: boolean;
  viewed_at: string;
  studied_at: string;
  practiced_at: string;
  mastered_at: string;
  completed_at: string;
  revision: number;
  updated_at: string;
}

export interface JourneyProgressSummary {
  journey_id: string;
  total_questions: number;
  completed: number;
  studied: number;
  practiced: number;
  mastered: number;
  percent_complete: number;
  states: QuestionState[];
}

export interface QuestionProgressResponse {
  api_version: string;
  state: QuestionState;
  summary: JourneyProgressSummary;
}

export interface CompletionUpdateRequestBody {
  completed: boolean;
  mutation_id: string;
}

export interface AttemptCreateRequestBody {
  outcome: AttemptOutcome;
  confidence?: number;
  response_time_ms?: number;
  mutation_id: string;
}

// ---------------------------------------------------------------------------
// GOAL-DRIVEN PLAN PREVIEW TYPES (issue #6, mirrors backend
// app/schemas/journeys.py PlanPreview*)
// ---------------------------------------------------------------------------

export type PlanDepth = "survey" | "standard" | "deep";

export interface PlanPreviewRequestBody {
  goal: string;
  source_type: "static_topic" | string;
  source_topic_id: string;
  target_level?: string;
  available_hours_per_week?: number;
  depth?: PlanDepth;
}

export interface EditablePlanObjective {
  title: string;
  kind?: string;
  source_section?: string;
  coverage?: string;
  [key: string]: unknown;
}

export interface EditablePlanModule {
  title: string;
  description?: string;
  objectives: EditablePlanObjective[];
  [key: string]: unknown;
}

export interface EditablePlanPhase {
  title: string;
  description?: string;
  modules: EditablePlanModule[];
  [key: string]: unknown;
}

export interface EditablePlan {
  phases: EditablePlanPhase[];
  [key: string]: unknown;
}

export interface PlanPreviewStats {
  module_count: number;
  objective_count: number;
  review_objective_count: number;
  estimated_weeks: number;
}

export interface PlanPreviewResponseBody {
  api_version: string;
  title: string;
  track: string;
  level: string;
  plan: EditablePlan;
  provenance: Record<string, unknown>;
  stats: PlanPreviewStats;
}

export interface JourneyCreateRequestBody {
  title: string;
  goal: string;
  source_type: string;
  source_topic_id: string;
  level?: string;
  plan?: EditablePlan;
  plan_provenance?: Record<string, unknown>;
}
