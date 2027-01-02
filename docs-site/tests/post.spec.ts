import { execFileSync } from "node:child_process";
import { existsSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

/** The sample post is a draft, so these tests build the site with drafts and serve it in place of the real one. */
const site = fileURLToPath(new URL("..", import.meta.url));
const built = `${site}.blume-verify/dist`;

test.beforeAll(() => {
  test.setTimeout(5 * 60 * 1000);
  execFileSync("npx", ["blume", "build", "--preview", "--isolated"], { cwd: site, stdio: "pipe" });
});

test.beforeEach(async ({ page }) => {
  await page.route("**/FastVideo/**", (route) => {
    let file = built + decodeURIComponent(new URL(route.request().url()).pathname).replace("/FastVideo", "");
    if (existsSync(file) && statSync(file).isDirectory()) file += "/index.html";
    return existsSync(file) ? route.fulfill({ path: file }) : route.fulfill({ status: 404 });
  });
});

test("a post shows its title, authors, text, figures and references", async ({ page }) => {
  await page.goto("/FastVideo/blog/example");
  await expect(page.getByRole("heading", { level: 1, name: "Every tool a post can use" })).toBeVisible();
  await expect(page.locator(".byline")).toContainText("Aryan Kumar");
  await expect(page.locator(".byline")).toContainText("min read");
  await expect(page.locator(".body")).toContainText("Open with the result");
  await expect(page.locator(".body figure")).toHaveCount(5);
  await page.locator(".body").getByRole("link", { name: "Yin et al., 2024" }).click();
  await expect(page.locator("#ref-dmd2")).toBeInViewport();
  await expect(page.locator(".steps [data-done]").first()).toBeVisible();
});

test("on a phone the contents open from one line and the post fits", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await page.goto("/FastVideo/blog/example");
  const contents = page.getByRole("navigation", { name: "On this page" });
  await expect(contents).toBeHidden();
  await page.getByText("Contents", { exact: true }).click();
  await contents.getByRole("link", { name: "Sources" }).click();
  await expect(page.getByRole("heading", { name: "Sources" })).toBeInViewport();
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
});

test.describe("without JavaScript", () => {
  test.use({ javaScriptEnabled: false, viewport: { width: 360, height: 740 } });
  test("the contents still list the sections", async ({ page }) => {
    await page.goto("/FastVideo/blog/example");
    await expect(page.getByRole("link", { name: "Sources", exact: true })).toBeVisible();
  });
});
