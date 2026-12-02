import { defineConfig, devices } from "@playwright/test";

/**
 * Browser E2E for the learning-journey reader (issues #7/#15/#17).
 *
 * Runs the real stack: the FastAPI backend on :8001 (seeded through the
 * same JourneyStore the generation funnel uses, so no LLM is needed) and
 * the Vite dev server on :5174 proxying /api to it. Auth resolves through
 * the localhost dev-auth bypass, exactly like local development.
 */
export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["github"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: "http://localhost:5174",
    trace: "retain-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: "bash e2e/start-backend.sh",
      port: 8001,
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    },
    {
      // The reader routes only register under this flag (issue #7).
      command: "npm run dev",
      env: { VITE_STUDY_READER_V1: "true" },
      port: 5174,
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    },
  ],
});
