import { expect, test, type Page } from "@playwright/test";
import { parse } from "yaml";

const wan = "/FastVideo/cookbook/wan/models/wan22-t2v";
const h3 = "/FastVideo/cookbook/minimax-h3/models/minimax-h3-t2v";
const qwen = "/FastVideo/cookbook/qwen-image21/models/qwen-image21-t2i";

test.beforeEach(async ({ page }) => {
  await page.route(/^https?:\/\/(?!127\.0\.0\.1|localhost)/, (request) => request.abort());
  await page.route("**/assets/cookbook-config/capacity/hardware.json", (route) =>
    route.fulfill({ path: "tests/fixtures/hardware.json", contentType: "application/json" }),
  );
});

const params = (page: Page) => Object.fromEntries(new URL(page.url()).searchParams);
const button = (page: Page, name: string) => page.getByRole("button", { name, exact: true });
const field = (page: Page, name: string) => page.getByLabel(name, { exact: true });
const tab = (page: Page, name: string) => page.getByRole("tab", { name, exact: true }).click();
const modes = (page: Page) => page.getByRole("group", { name: "Run mode", exact: true }).getByRole("button");
async function serving(page: Page) {
  await button(page, "Serving").click();
  await page.locator(".matrix-advanced > summary").click();
}
async function chooseHardware(page: Page, query: string) {
  await page
    .getByRole("button", { name: /Find or add|Choose hardware|Change hardware/ })
    .first()
    .click();
  await page.getByLabel("Search hardware", { exact: true }).fill(query);
  await page
    .getByRole("radio", { name: new RegExp(query, "i") })
    .first()
    .click();
}

test("sizes, counts and ports that cannot run are refused", async ({ page }) => {
  await page.goto(wan);
  for (const [name, value] of [
    ["Height", "-5"],
    ["Width", "0"],
    ["Frames", "-1"],
  ]) {
    const input = field(page, name);
    const original = await input.inputValue();
    await input.fill(value);
    await expect(input).toHaveAttribute("aria-invalid", "true");
    await expect(page.getByRole("alert")).toContainText("Enter valid numeric settings");
    await expect(button(page, "Copy example + command")).toBeDisabled();
    await expect(button(page, "Copy link")).toBeDisabled();
    await input.fill(original);
    await expect(button(page, "Copy example + command")).toBeEnabled();
  }
  await serving(page);
  for (const value of ["0", "70000"]) {
    await field(page, "Port").fill(value);
    await expect(button(page, "Copy config + command")).toBeDisabled();
  }

  await page.goto(wan + "?height=-5&width=640");
  await expect(page.locator(".recipe-link-note")).toContainText("ignored: Height.");
  await expect(field(page, "Height")).toHaveValue("720");
  await expect(field(page, "Width")).toHaveValue("640");
});

test("a cleared number takes the generated code off the page until it is filled in", async ({ page }) => {
  await page.goto(wan);
  const command = field(page, "Inference command");
  const source = field(page, "Source example");
  await expect(command).toBeVisible();
  await field(page, "Height").fill("");
  await expect(command).toHaveCount(0);
  await tab(page, "Python example");
  await expect(source).toHaveCount(0);
  await field(page, "Height").fill("480");
  await expect(source).toContainText("height=480");

  await page.goto(wan);
  await serving(page);
  await field(page, "Port").fill("");
  await expect(field(page, "Server command")).toHaveCount(0);
  await tab(page, "config.yaml");
  await expect(source).toHaveCount(0);
});

test("a recipe that is one script offers one way to run it", async ({ page }) => {
  await page.goto(wan);
  await expect(modes(page)).toHaveText(["Python SDK", "Serving"]);
  await page.goto(h3);
  await expect(modes(page)).toHaveText(["Python SDK"]);
  await page.goto(h3 + "?mode=cli");
  await expect(button(page, "Python SDK")).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".recipe-link-note")).toHaveCount(0);
  await expect.poll(() => params(page)).toEqual({});
});

test("a recipe with its own config keeps distinct SDK and CLI commands", async ({ page }) => {
  await page.goto(qwen);
  await expect(modes(page)).toHaveText(["Python SDK", "CLI"]);
  const command = field(page, "Inference command");
  await expect(command).toContainText("VideoGenerator.from_config");
  await button(page, "CLI").click();
  await expect(command).toContainText("fastvideo generate --config config.yaml");
  await expect.poll(() => params(page)).toEqual({ mode: "cli" });
  await page.reload();
  await expect(button(page, "CLI")).toHaveAttribute("aria-pressed", "true");
});

test("choosing a single-GPU machine sets a source recipe to one GPU", async ({ page }) => {
  const gpus = (name: string) => page.getByRole("group", { name: "GPU count" }).getByRole("button", { name });
  await page.goto(h3);
  await chooseHardware(page, "DGX Spark");
  await expect(gpus("1")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByText(/^Set to 1 GPU for /)).toBeVisible();
  await expect(field(page, "Inference command")).toContainText("--num-gpus '1'");
  await expect.poll(() => params(page).num_gpus).toBe("1");
  await gpus("2").click();
  await expect(field(page, "Inference command")).toContainText("--num-gpus '2'");

  await page.goto(wan);
  await chooseHardware(page, "RTX 5090");
  await expect(field(page, "GPU count")).toHaveValue("2");
  await chooseHardware(page, "DGX Spark");
  await expect(field(page, "GPU count")).toHaveValue("1");
  await tab(page, "Python example");
  await expect(field(page, "Source example")).toContainText("num_gpus=1,");
});

test("lowering the GPU count makes pinned parallelism in a source config automatic", async ({ page }) => {
  await page.goto(wan);
  await button(page, "Serving").click();
  await tab(page, "config.yaml");
  const engine = async () => parse(await field(page, "Source example").innerText()).generator.engine;
  await expect(field(page, "Source example")).toContainText("sp_size: 2");
  await field(page, "GPU count").fill("4");
  expect(await engine()).toMatchObject({ num_gpus: 4, parallelism: { tp_size: 1, sp_size: 2 } });
  await field(page, "GPU count").fill("1");
  expect(await engine()).toMatchObject({ num_gpus: 1, parallelism: { tp_size: 1, sp_size: -1 } });
});

for (const [control, value, parameter] of [
  ["Search recipes", "FastPAN2", "q=FastPAN2"],
  ["Model family", "Wan", "family=Wan"],
  ["Task", "Image to video", "task=Image\\+to\\+video"],
  ["Runtime", "mlx", "runtime=mlx"],
]) {
  test(`${control} used before the page is interactive still filters`, async ({ page }) => {
    let release!: () => void;
    const scripts = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route("**/_astro/*.js", async (route) => {
      await scripts;
      await route.continue();
    });
    await page.goto("/FastVideo/cookbook", { waitUntil: "commit" });
    const input = page.getByLabel(control, { exact: true });
    if (control === "Search recipes") await input.fill(value);
    else await input.selectOption(value);
    release();
    await expect(page).toHaveURL(new RegExp(parameter));
    await expect(page.locator(".recipe-card")).not.toHaveCount(41);
    await expect(input).toHaveValue(value);
  });
}
