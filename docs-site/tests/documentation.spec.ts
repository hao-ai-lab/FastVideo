import { expect, test } from "@playwright/test";

test("Omni Apple silicon links open the published guide and MLX recipe", async ({ page }) => {
  for (const slash of ["", "/"]) {
    await page.goto(`/FastVideo/cookbook/minimax-h3/fasth3-omniref${slash}`);
    const guide = page.getByRole("link", { name: "FastH3 Omni on MLX", exact: true });
    await expect(guide).toHaveAttribute("href", "/FastVideo/inference/fasth3_omniref_mlx");
    await guide.click();
    await expect(page).toHaveURL(/\/FastVideo\/inference\/fasth3_omniref_mlx\/?$/);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  }
  await page.goto("/FastVideo/cookbook/minimax-h3/fasth3-omniref");
  await page.getByRole("link", { name: "MLX recipe", exact: true }).click();
  await expect(page.getByLabel("Inference command")).toContainText("--mlx-checkpoint");
});

test("GitHub stars refresh automatically and survive a failed refresh", async ({ page }) => {
  await page.clock.install();
  let requests = 0;
  await page.route("https://api.github.com/repos/hao-ai-lab/FastVideo", async (route) => {
    requests++;
    if (requests === 2) return route.fulfill({ status: 503, body: "Unavailable" });
    await route.fulfill({ json: { stargazers_count: requests === 1 ? 4612 : 5234 } });
  });
  await page.goto("/FastVideo");
  const stars = page.locator(".home-github-stars");
  await expect(stars).toHaveText("4.6k");
  await expect(stars).toHaveAccessibleName("4.6k stars, FastVideo on GitHub");
  await page.clock.fastForward(5 * 60 * 1000);
  await expect.poll(() => requests).toBe(2);
  await expect(stars).toHaveText("4.6k");
  await page.clock.fastForward(5 * 60 * 1000);
  await expect(stars).toHaveText("5.2k");
});

test("GitHub rate limits leave a usable Star link without a fabricated count", async ({ page }) => {
  await page.route("https://api.github.com/repos/hao-ai-lab/FastVideo", (route) =>
    route.fulfill({ status: 403, json: { message: "API rate limit exceeded" } }),
  );
  await page.goto("/FastVideo");
  const stars = page.getByRole("link", { name: "Star FastVideo on GitHub", exact: true });
  await expect(stars).toHaveText("Star");
  await expect(stars).toHaveAttribute("href", "https://github.com/hao-ai-lab/FastVideo");
});

test("documentation navigation opens transferred guides", async ({ page }) => {
  await page.goto("/FastVideo/overview");
  await expect(page.getByRole("heading", { level: 1, name: "Overview", exact: true })).toBeVisible();
  await page.locator("#blume-nav-drawer").getByRole("link", { name: "Installation", exact: true }).click();
  await expect(page).toHaveURL(/getting_started\/installation/, { timeout: 30000 });
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible({ timeout: 30000 });
});

test("Bernini editing guide publishes the pinned recipe and links from the basic tutorial", async ({ page }) => {
  await page.goto("/FastVideo/inference/examples/basic");
  await expect(page.getByRole("link", { name: "basic_bernini_r.py", exact: true })).toHaveAttribute(
    "href",
    "https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_bernini_r.py",
  );
  await page.getByRole("link", { name: "checkpoint preparation and inference guide", exact: true }).click();
  await expect(page).toHaveURL(/\/inference\/bernini_r\/?$/);
  await expect(page.getByRole("heading", { level: 1, name: "Bernini-R video editing" })).toBeVisible();
  await expect(page.locator("main")).toContainText("ff4c5d4d2d31365c2ffeb30e9753065ee18f58ce");
  await expect(page.locator("main")).toContainText("test_bernini_similarity.py");
  await expect(page.locator("main")).toContainText("Minimum VRAM is unknown");
  await expect(page.locator("main")).toContainText("Serving YAML and cookbook deployment: N/A");
  await expect(
    page.locator("#blume-nav-drawer").getByRole("link", { name: "Bernini-R video editing", exact: true }),
  ).toHaveAttribute("href", "/FastVideo/inference/bernini_r");
});

test("the home page leads to the docs, the cookbook and the blog", async ({ page }) => {
  for (const [name, url] of [
    ["Get started", /getting_started\/quick_start/],
    ["Browse recipes", /\/cookbook/],
    ["All posts", /\/blog/],
  ] as const) {
    await page.goto("/FastVideo");
    await page.getByRole("link", { name, exact: true }).click();
    await expect(page).toHaveURL(url);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  }
});

test("install tabs switch by click and arrow key, and Copy takes the visible command", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.goto("/FastVideo");
  const install = page.locator("code-tabs").first();
  await install.getByRole("tab", { name: "CUDA 13" }).click();
  await expect(install.getByRole("tabpanel")).toContainText("cu130");
  await page.keyboard.press("ArrowRight");
  await expect(install.getByRole("tab", { name: "DGX Spark" })).toBeFocused();
  await install.getByRole("button", { name: "Copy" }).click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain("git submodule update");
});

test("the hero can be paused, and waits for the reader when motion is reduced", async ({ page }) => {
  await page.goto("/FastVideo");
  const picture = page.locator("hero-picture");
  const drawn = () => picture.locator("canvas").evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL());
  await picture.getByRole("button", { name: "Pause", exact: true }).click();
  await expect(picture.getByRole("button", { name: "Play", exact: true })).toBeVisible();
  await page.waitForTimeout(300);
  const held = await drawn();
  await page.waitForTimeout(500);
  expect(await drawn()).toBe(held);
  await picture.getByRole("button", { name: "Play", exact: true }).click();
  await expect.poll(drawn).not.toBe(held);

  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.reload();
  await expect(picture.getByRole("button", { name: "Play", exact: true })).toBeVisible();
  await page.waitForTimeout(1000);
  const still = await drawn();
  await page.waitForTimeout(500);
  expect(await drawn()).toBe(still);
});

test("clicking the hero draws another picture", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/FastVideo");
  const canvas = page.locator("hero-picture canvas");
  const drawn = () => canvas.evaluate((element: HTMLCanvasElement) => element.toDataURL());
  await page.waitForTimeout(500);
  const before = await drawn();
  await page.getByRole("button", { name: "New picture", exact: true }).press("Enter");
  const next = await drawn();
  expect(next).not.toBe(before);
  const { width } = (await canvas.boundingBox())!;
  await canvas.click({ position: { x: width - 40, y: 40 } });
  expect(await drawn()).not.toBe(next);
});

test("the brand guide offers the logo as files", async ({ page }) => {
  await page.goto("/FastVideo/design");
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: /Mark, black/ }).click();
  expect((await download).suggestedFilename()).toBe("fastvideo-mark-black.svg");
});

test("the brand guide is also published as Markdown", async ({ request }) => {
  const response = await request.get("/FastVideo/design.md");
  expect(response.ok()).toBe(true);
  expect(await response.text()).toContain("# FastVideo design");
});

test("the about page lists the channels and the contacts", async ({ page }) => {
  await page.goto("/FastVideo/about");
  for (const name of ["Slack", "WeChat", "Open an issue", "Read the policy", "Email us"])
    await expect(page.locator("main").getByRole("link", { name, exact: true })).toBeVisible();
});

test("clicking a post's cover opens the post", async ({ page }) => {
  await page.goto("/FastVideo/blog");
  const card = page.locator("article").first();
  const onTop = await card.evaluate((element) => {
    element.scrollIntoView();
    const { left, top } = element.getBoundingClientRect();
    return document
      .elementFromPoint(left + 20, top + 80)
      ?.closest("a")
      ?.getAttribute("href");
  });
  expect(onTop).toBe(await card.locator("a").getAttribute("href"));
});

test("home and Impact lead to the projects built on FastVideo", async ({ page }) => {
  for (const [from, name] of [
    ["", "projects and papers built on FastVideo"],
    ["/impact", "See all projects"],
  ]) {
    await page.goto("/FastVideo" + from);
    await page.getByRole("link", { name, exact: true }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Built on FastVideo" })).toBeVisible();
  }
});

test("the blog lists posts newest first", async ({ page }) => {
  await page.goto("/FastVideo/blog");
  const dates = await page
    .locator("main time")
    .evaluateAll((times) => times.map((time) => time.getAttribute("datetime")!));
  expect(dates.length).toBeGreaterThan(20);
  expect(dates).toEqual([...dates].sort().reverse());
});

test("the main pages fit a phone", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  for (const path of [
    "",
    "/blog",
    "/design",
    "/impact",
    "/used-by",
    "/about",
    "/cookbook",
    "/fast-models",
    "/overview",
  ]) {
    await page.goto("/FastVideo" + path);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
  }
});

test("Fast Models connects the overview, family collections, and checkpoints", async ({ page }) => {
  await page.goto("/FastVideo/overview");
  await page.locator("#blume-nav-drawer").getByRole("link", { name: "Fast Models", exact: true }).click();
  await expect(page).toHaveURL(/FastVideo\/fast-models$/);
  await expect(page.getByRole("heading", { level: 1, name: "Fast Models", exact: true })).toBeVisible();
  for (const family of ["MiniMax H3", "Wan", "PAN 2"]) {
    await expect(page.getByRole("heading", { level: 2, name: family, exact: false })).toBeVisible();
  }
  await expect(page.getByRole("link", { name: "Wan collection", exact: true })).toHaveAttribute(
    "href",
    "https://huggingface.co/collections/FastVideo/fastwan",
  );
  await expect(page.locator('a[href="https://huggingface.co/FastVideo/FastWan-QAD-FP8-1.3B"]').first()).toBeVisible();
  const checkpoints = await page
    .locator('a[href^="https://huggingface.co/FastVideo/"]')
    .evaluateAll((links) => [...new Set(links.map((link) => link.getAttribute("href")))]);
  expect(checkpoints.length).toBeGreaterThanOrEqual(18);
  await expect(
    page.locator("#blume-nav-drawer").getByRole("link", { name: "Fast Models", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("Python API basics renders Python signatures within the Blume shell", async ({ page }) => {
  await page.goto("/FastVideo/getting_started/v1_api");
  await expect(page.getByRole("heading", { name: "Python API basics", exact: true })).toBeVisible();
  await expect(page.locator('[id="fastvideo.entrypoints.video_generator.VideoGenerator"]')).toBeVisible();
  await expect(page.locator(".python-reference")).toContainText("from_pretrained");
  for (const description of [
    "The inference arguments",
    "The executor class to use for inference",
    "Whether to log statistics",
    "Optional multiprocessing.Queue to forward worker logs to",
  ]) {
    await expect(page.locator(".python-reference")).toContainText(description);
  }
  await expect(page.getByRole("button", { name: "Search", exact: true })).toBeVisible();
});

test("the API overview resolves Python references and guide links", async ({ page }) => {
  await page.goto("/FastVideo/api");
  const reference = page.locator(".python-reference");
  await expect(reference.getByRole("link", { name: "API contracts and sampling", exact: true })).toHaveAttribute(
    "href",
    "/FastVideo/api/fastvideo/api#fastvideo.api",
  );
  await reference.getByRole("link", { name: "fastvideo.VideoGenerator", exact: true }).click();
  await expect(page.locator('[id="fastvideo.VideoGenerator"]')).toBeVisible();
  await page.goto("/FastVideo/api");
  await page.locator(".python-reference").getByRole("link", { name: "Python API basics", exact: true }).click();
  await expect(page).toHaveURL(/\/FastVideo\/getting_started\/v1_api$/);
  await expect(page.getByRole("heading", { name: "Python API basics", exact: true })).toBeVisible();
});

test("generated module links stay inside the transferred Python reference", async ({ page }) => {
  await page.goto("/FastVideo/api/fastvideo");
  await page.getByRole("link", { name: "configs", exact: true }).click();
  await expect(page).toHaveURL(/FastVideo\/api\/fastvideo\/configs/);
});

test("search finds a transferred guide and opens it by keyboard", async ({ page }) => {
  test.setTimeout(180000);
  await page.goto("/FastVideo");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  const query = page.getByRole("combobox", { name: "Search docs", exact: true });
  await query.fill("offloading");
  await expect(page.getByRole("option", { name: /offloading/i }).first()).toBeVisible({ timeout: 120000 });
  await query.press("Enter");
  await expect(page).toHaveURL(/FastVideo\/inference\/offloading/, { timeout: 30000 });
});

test("the model catalog filters by family and checkpoint name", async ({ page }) => {
  await page.goto("/FastVideo/fast-models");
  const catalog = page.locator(".model-catalog");
  await expect(catalog.getByRole("status")).toHaveText("44 checkpoints");
  await page.getByRole("button", { name: "Wan", exact: true }).click();
  await expect(catalog.getByRole("status")).toHaveText("10 checkpoints");
  await page.getByRole("searchbox", { name: "Search checkpoints", exact: true }).fill("FastMetal 14B");
  await expect(catalog.getByRole("status")).toHaveText("1 checkpoint");
  await page.getByRole("button", { name: "All models", exact: true }).click();
  await page.getByRole("searchbox").fill("NVFP4");
  const codes = await catalog.locator(".model-checkpoints code").allInnerTexts();
  expect(codes.length).toBeGreaterThan(0);
  expect(codes.every((text) => /NVFP4|NVPF4|QAD/.test(text))).toBe(true);
  await expect(catalog.getByText("FastVideo/FastVideo-FastH3-8-Step-V2-FP8", { exact: true })).toHaveCount(0);
  await page.getByRole("searchbox").fill("no-such-model");
  await expect(catalog.getByRole("status")).toHaveText("0 checkpoints");
  await page.getByRole("button", { name: "Clear filters", exact: true }).click();
  await expect(catalog.getByRole("status")).toHaveText("44 checkpoints");
});

test("hardware guides are grouped below general inference tasks", async ({ page }) => {
  await page.goto("/FastVideo/overview");
  const nav = page.locator("#blume-nav-drawer");
  await expect(nav.getByRole("link", { name: "Two DGX Sparks", exact: true })).not.toBeVisible();
  await nav.getByText("Hardware", { exact: true }).click();
  await nav.getByRole("link", { name: "Two DGX Sparks", exact: true }).click();
  await expect(page).toHaveURL(/getting_started\/installation\/spark_pair/);
});

test("family runbooks use React model cards without the old cookbook runtime", async ({ page }) => {
  await page.goto("/FastVideo/cookbook/wan/");
  await expect(page.locator(".recipe-card").first()).toBeVisible();
  await expect(page.getByRole("button", { name: "Search", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "← All recipes", exact: true })).toHaveAttribute(
    "href",
    /\/FastVideo\/cookbook$/,
  );
  await expect(page.locator('script[src*="/assets/cookbook.js"],link[href*="cookbook-runbooks.css"]')).toHaveCount(0);
});

test("generated example titles render once and retain their original fragment", async ({ page }) => {
  await page.goto("/FastVideo/inference/examples/basic");
  await expect(page.getByRole("heading", { name: "Basic Video Generation Tutorial", exact: true })).toHaveCount(1);
  await expect(page.locator('[id="basic-video-generation-tutorial"]')).toHaveCount(1);
  await expect(page.locator("article")).toContainText("examples/inference/basic");
});

test("hardware overview distinguishes runtime support and AMD documentation limits", async ({ page }) => {
  await page.goto("/FastVideo/getting_started/hardware");
  const table = page.getByRole("table");
  for (const platform of ["RTX", "data center", "DGX Spark", "Apple Silicon", "AMD"]) {
    await expect(table).toContainText(platform);
  }
  await page.getByRole("link", { name: "ROCm support and current limits", exact: true }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("AMD ROCm");
  await expect(page.locator("article")).toContainText("not currently documented");
});
