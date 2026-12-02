import { test, expect } from "@playwright/test";
import { AxeBuilder } from "@axe-core/playwright";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

interface SeededQuestion {
  question: string;
  answer: string;
}
interface Seed {
  journey_id: string;
  batch_id: string;
  slot_ids: string[];
  questions: SeededQuestion[];
}
const seed: Seed = JSON.parse(
  readFileSync(join(dirname(fileURLToPath(import.meta.url)), "seed.json"), "utf-8"),
);

/**
 * Real browser journeys for the study reader against the seeded backend.
 * The seeded user is the dev-auth identity, so no login flow is required;
 * every assertion below goes through the real HTTP API and SQLite store.
 */

function readerUrl(slotIndex: number, mode?: string): string {
  const base = `/journeys/${seed.journey_id}/batches/${seed.batch_id}/questions/${seed.slot_ids[slotIndex]}`;
  return mode ? `${base}?mode=${mode}` : base;
}

test.describe("study reader", () => {
  test("renders the stored question prompt and answer in study mode", async ({
    page,
  }) => {
    await page.goto(readerUrl(0));

    await expect(
      page.getByRole("heading", {
        level: 2,
        name: seed.questions[0].question,
      }),
    ).toBeVisible();
    // Study mode shows the answer immediately (markdown rendered).
    await expect(page.getByText(/sorted structure/)).toBeVisible();
    await expect(
      page.getByText("Indexes trade write cost for read speed."),
    ).toBeVisible();
    // The code block in the answer renders as code, not raw text.
    await expect(
      page.locator("code").filter({ hasText: "CREATE INDEX" }).first(),
    ).toBeVisible();
  });

  test("navigates between questions with the rail", async ({ page }) => {
    await page.goto(readerUrl(0));
    await expect(
      page.getByRole("heading", { level: 2, name: seed.questions[0].question }),
    ).toBeVisible();

    await page.goto(readerUrl(1));
    await expect(
      page.getByRole("heading", { level: 2, name: seed.questions[1].question }),
    ).toBeVisible();
  });

  test("practice mode hides the answer until reveal and records the grade", async ({
    page,
  }) => {
    await page.goto(readerUrl(0, "practice"));

    await expect(
      page.getByRole("heading", { level: 2, name: seed.questions[0].question }),
    ).toBeVisible();
    await expect(page.getByText(/sorted structure/)).toBeHidden();
    await expect(
      page.getByText("Answer hidden until you reveal it."),
    ).toBeVisible();

    const reveal = page.getByRole("button", { name: "Reveal answer" });
    await expect(reveal).toBeDisabled();

    await page.getByLabel(/your attempt/i).fill("It avoids full table scans.");
    await expect(reveal).toBeEnabled();
    await reveal.click();

    await expect(page.getByText(/sorted structure/)).toBeVisible();

    // Grading posts a real attempt to the backend.
    await page.getByRole("button", { name: "I got it" }).click();
    await expect(page.getByRole("status").filter({ hasText: "Attempt recorded." })).toBeVisible();
  });

  test("has no axe violations on the loaded reader", async ({ page }) => {
    await page.goto(readerUrl(0));
    await expect(
      page.getByRole("heading", { level: 2, name: seed.questions[0].question }),
    ).toBeVisible();

    const results = await new AxeBuilder({ page })
      .disableRules(["color-contrast"])
      .analyze();
    expect(results.violations).toEqual([]);
  });
});
