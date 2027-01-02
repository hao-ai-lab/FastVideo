import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test, type Browser, type Page } from "@playwright/test";
import { parse } from "yaml";
import { linkName } from "../lib/share-link";

const route = "/FastVideo/cookbook/minimax-h3/fasth3-8step";
const wan = "/FastVideo/cookbook/wan/models/wan22-t2v";
const pika = "/FastVideo/cookbook/minimax-h3/models/pika-h3-flex-t2va";

async function offline(page: Page) {
  await page.route(/^https?:\/\/(?!127\.0\.0\.1|localhost)/, (request) => request.abort());
  await page.route("**/assets/cookbook-config/capacity/hardware.json", (route) =>
    route.fulfill({ path: "tests/fixtures/hardware.json", contentType: "application/json" }),
  );
}
test.beforeEach(async ({ page }) => offline(page));

/** A browser with no history, storage or state from the page that produced the link. */
async function freshBrowser(browser: Browser, url: string) {
  const context = await browser.newContext();
  const page = await context.newPage();
  await offline(page);
  await page.goto(url);
  return page;
}
const params = (page: Page) => Object.fromEntries(new URL(page.url()).searchParams);
const button = (page: Page, name: string) => page.getByRole("button", { name, exact: true });
const chip = (page: Page, group: string, name: string) =>
  page.getByRole("group", { name: group, exact: true }).getByRole("button", { name, exact: true }).click();
const tab = (page: Page, name: string) => page.getByRole("tab", { name, exact: true }).click();
const text = (page: Page, label: string) => page.getByLabel(label, { exact: true }).innerText();
const note = (page: Page) => page.locator(".recipe-link-note");
async function advanced(page: Page) {
  const details = page.locator(".matrix-advanced");
  if ((await details.getAttribute("open")) === null) await details.locator("summary").first().click();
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

/** The docs theme re-renders the page when history returns to the entry it first loaded; wait for that. */
async function backToFirstEntry(page: Page) {
  const rendered = page.evaluate(
    () => new Promise((resolve) => document.addEventListener("astro:page-load", resolve, { once: true })),
  );
  await page.goBack();
  await rendered;
}

/** Runs generated shell text with the launch programs stubbed, and reports what it wrote and passed to them. */
function runShell(command: string) {
  const directory = mkdtempSync(join(tmpdir(), "cookbook-link-"));
  const stubs = ["curl", "fastvideo"].map((name) => name + "() { printf '%s\\0' \"$@\"; }").join("\n");
  try {
    const stdout = execFileSync("bash", ["-c", stubs + "\n" + command], { cwd: directory, encoding: "utf8" });
    const files = readdirSync(directory);
    const config = files.includes("config.yaml") ? parse(readFileSync(join(directory, "config.yaml"), "utf8")) : null;
    return { args: stdout.split("\0"), files, config };
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
}

test("an edited catalog recipe opens with the same settings and output from its link", async ({ page, browser }) => {
  await page.goto(route);
  await advanced(page);
  await page.getByLabel("Port", { exact: true }).fill("9000");
  await page.getByLabel("Served model name", { exact: true }).fill("studio-h3");
  await page.getByLabel("Seed", { exact: true }).fill("0");
  await chip(page, "Offload VAE to CPU", "Off");
  await chip(page, "NVFP4 video decoder", "NVFP4 8L · fast");
  await chip(page, "Run mode", "CLI");
  await tab(page, "config.yaml");
  await expect
    .poll(() => params(page))
    .toEqual({
      mode: "cli",
      view: "file",
      port: "9000",
      served_model_name: "studio-h3",
      seed: "0",
      "offload.vae": "false",
      video_decode_backend: "h3-vae",
      h3_vae_nvfp4_decoder: "./fasth3-nvfp4-vae/fast-8L/decoder-nvfp4.safetensors",
    });
  const yaml = await text(page, "Generated YAML");
  await tab(page, "Commands");
  const command = await text(page, "Inference command");
  await chip(page, "Run mode", "Serving");
  await page.locator(".recipe-request-code > summary").click();
  const client = await text(page, "Client command");
  await chip(page, "Run mode", "CLI");
  await tab(page, "config.yaml");

  const other = await freshBrowser(browser, page.url());
  await expect(other.getByLabel("Generated YAML", { exact: true })).toHaveText(yaml, { useInnerText: true });
  await expect(button(other, "CLI")).toHaveAttribute("aria-pressed", "true");
  await expect(other.locator(".matrix-advanced")).toHaveAttribute("open", "");
  await expect(other.getByLabel("Port", { exact: true })).toHaveValue("9000");
  await expect(other.getByLabel("Seed", { exact: true })).toHaveValue("0");
  await expect(note(other)).toHaveCount(0);
  await tab(other, "Commands");
  expect(await text(other, "Inference command")).toBe(command);
  await chip(other, "Run mode", "Serving");
  await other.locator(".recipe-request-code > summary").click();
  expect(await text(other, "Client command")).toBe(client);
  await other.context().close();
});

test("an edited source recipe opens with the same variant, settings and output from its link", async ({
  page,
  browser,
}) => {
  await page.goto(pika);
  await chip(page, "Recipe variant", "Pika H3 Flex keyframes");
  await chip(page, "Resolution", "480p");
  await chip(page, "Aspect ratio", "9:16");
  await chip(page, "Duration", "10 s (243 frames)");
  await chip(page, "VAE decoder", "NVFP4 36L quality");
  await expect
    .poll(() => params(page))
    .toEqual({
      recipe: "pika-h3-flex-keyframes",
      resolution: "480p",
      aspect: "9:16",
      duration: "10",
      nvfp4_decoder: "./fasth3-nvfp4-vae/quality-36L/decoder-nvfp4.safetensors",
    });
  const command = await text(page, "Inference command");
  await tab(page, "Python example");
  const source = await text(page, "Source example");

  const other = await freshBrowser(browser, page.url());
  await expect(other.getByLabel("Source example", { exact: true })).toHaveText(source, { useInnerText: true });
  await expect(button(other, "Pika H3 Flex keyframes")).toHaveAttribute("aria-pressed", "true");
  await expect(button(other, "480p")).toHaveAttribute("aria-pressed", "true");
  await expect(note(other)).toHaveCount(0);
  await tab(other, "Commands");
  expect(await text(other, "Inference command")).toBe(command);
  await other.context().close();
});

test("a source value put back to the recipe's own leaves the output as it started", async ({ page }) => {
  await page.goto(pika);
  const command = page.getByLabel("Inference command", { exact: true });
  await expect(command).toContainText("python");
  const baseline = await command.innerText();
  await chip(page, "Resolution", "480p");
  await chip(page, "Resolution", "768p");
  expect(await command.innerText()).toBe(baseline);
  await expect.poll(() => params(page)).toEqual({});
});

test("a source serving link restores its YAML, server settings and request", async ({ page, browser }) => {
  await page.goto(wan);
  await chip(page, "Run mode", "Serving");
  await advanced(page);
  await page.getByLabel("Port", { exact: true }).fill("9005");
  await page.getByLabel("Height", { exact: true }).fill("512");
  await button(page, "Show request").click();
  await expect.poll(() => params(page)).toEqual({ mode: "serving", port: "9005", height: "512" });
  const command = await text(page, "Server command");
  const client = await text(page, "Client command");
  await tab(page, "config.yaml");
  const yaml = await text(page, "Source example");

  const other = await freshBrowser(browser, page.url());
  await expect(other.getByLabel("Source example", { exact: true })).toHaveText(yaml, { useInnerText: true });
  await expect(other.getByLabel("Port", { exact: true })).toHaveValue("9005");
  await tab(other, "Commands");
  expect(await text(other, "Server command")).toBe(command);
  await button(other, "Show request").click();
  expect(await text(other, "Client command")).toBe(client);
  await other.context().close();
});

test("links carry only changes from the recipe, and Reset removes them", async ({ page }) => {
  await page.goto(route);
  await advanced(page);
  const port = page.getByLabel("Port", { exact: true });
  await port.fill("9000");
  await expect.poll(() => params(page)).toEqual({ port: "9000" });
  await port.fill("8000");
  await expect.poll(() => params(page)).toEqual({});
  await port.fill("70000");
  await page.getByLabel("Seed", { exact: true }).fill("7");
  await expect.poll(() => params(page)).toEqual({ seed: "7" });
  await expect(button(page, "Copy link")).toBeDisabled();
  await button(page, "Reset changes").click();
  await expect.poll(() => params(page)).toEqual({});

  await page.goto(wan);
  await page.getByLabel("Height", { exact: true }).fill("512");
  await expect.poll(() => params(page)).toEqual({ height: "512" });
  await button(page, "Reset changes").click();
  await expect.poll(() => params(page)).toEqual({});
});

test("Copy link leaves prompts, paths and keys out and says so", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const clipboard = () => page.evaluate(() => navigator.clipboard.readText());
  const copied = page.getByText(/^Link copied without /);
  await page.goto("/FastVideo/cookbook/minimax-h3/fasth3-trim");
  await advanced(page);
  await page.getByLabel("Prompt", { exact: true }).fill("A private storyboard.");
  await page.getByLabel("Output directory", { exact: true }).fill("/Users/me/renders");
  await page.getByLabel("Served model name", { exact: true }).fill("hf_abcdefghijklmnop1234");
  await page.getByLabel("Seed", { exact: true }).fill("5");
  await button(page, "Copy link").click();
  await expect(copied).toContainText("Prompt");
  await expect(copied).toContainText("Output directory");
  await expect(copied).toContainText("Served model name");
  expect(await clipboard()).toBe(page.url());
  expect(params(page)).toEqual({ seed: "5" });

  await page.goto("/FastVideo/cookbook/wan/wan21-i2v");
  await chip(page, "Run mode", "CLI");
  await page.getByLabel("Source image path", { exact: true }).fill("/data/first-frame.png");
  await button(page, "Copy link").click();
  await expect(page.getByText(/^Link copied without Source image path;/)).toBeVisible();
  expect(params(page)).toEqual({ mode: "cli" });
  expect(await clipboard()).toBe(page.url());

  await page.goto("/FastVideo/cookbook/wan/models/fastmetal-1-3b-mlx");
  await page.getByLabel("Prompt", { exact: true }).fill("A private storyboard.");
  await button(page, "Copy link").click();
  await expect(page.getByText(/^Link copied without Prompt;/)).toBeVisible();
  expect(params(page)).toEqual({});
});

test("a bad catalog link keeps the recipe values and says what was ignored", async ({ page }) => {
  await page.goto(
    route +
      "?deployment=nope&mode=teleport&view=pdf&port=70000&seed=1%3Btouch+x&num_gpus=3.5" +
      "&output_dir=%2Fetc&served_model_name=sk-live-abcdefgh12345678&nope=1&<b>=2&width=1344",
  );
  await expect(note(page)).toContainText("ignored: hardware backend, run mode, output tab,");
  await expect(note(page)).toContainText("2 unrecognized settings.");
  for (const label of ["Port", "Seed", "GPU count", "Output directory", "Served model name"])
    await expect(note(page)).toContainText(label);
  await expect(note(page)).not.toContainText("touch");
  await expect.poll(() => params(page)).toEqual({ deployment: "fasth3-8step/cuda-rest" });
  await expect(page.getByText("Schema checks passed", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Use baseline for/ })).toHaveCount(0);
  await button(page, "Reset changes").click();
  await expect(note(page)).toHaveCount(0);
});

test("a link with settings that cannot work together drops the one that does not fit", async ({ page }) => {
  await page.goto(route + "?num_gpus=2&seed=3");
  await expect(note(page)).toContainText("ignored: GPU count.");
  await expect(page.getByLabel("Seed", { exact: true })).toHaveValue("3");
  await expect(page.getByLabel("GPU count", { exact: true })).toHaveValue("4");
  await expect(page.getByText("Schema checks passed", { exact: true })).toBeVisible();
});

test("a bad source link keeps the recipe values and says what was ignored", async ({ page }) => {
  await page.goto(
    pika + "?recipe=missing&mode=serving&resolution=4k&num_gpus=3&seed=1%27%3B+touch+x%3B+%27&nope=%24(id)",
  );
  await expect(note(page)).toContainText("ignored: recipe variant, run mode, Resolution, GPU count, Seed,");
  await expect(note(page)).toContainText("and 1 unrecognized setting.");
  await expect(page.getByLabel("Inference command", { exact: true })).not.toContainText("touch");
  await expect.poll(() => params(page)).toEqual({});

  await page.goto(wan + "?mode=serving&height=1.5&prompt=hello&port=9001");
  await expect(note(page)).toContainText("ignored: Height and 1 unrecognized setting.");
  await expect.poll(() => params(page)).toEqual({ mode: "serving", port: "9001" });
  await expect(button(page, "Copy link")).toBeEnabled();
});

const payload = "x'; touch pwned; echo '$(touch pwned2) `touch pwned3` \"&|<>";

test("shell metacharacters from a catalog link stay quoted, as they do when typed", async ({ page, browser }) => {
  const query = new URLSearchParams({ served_model_name: payload, view: "file" });
  await page.goto(route + "?" + query);
  await expect(note(page)).toHaveCount(0);
  const linkedYaml = await text(page, "Generated YAML");
  await tab(page, "Commands");
  await page.locator(".recipe-request-code > summary").click();
  const linked = await text(page, "Client command");

  const typed = await freshBrowser(browser, route);
  await advanced(typed);
  await typed.getByLabel("Served model name", { exact: true }).fill(payload);
  await typed.locator(".recipe-request-code > summary").click();
  expect(await text(typed, "Client command")).toBe(linked);
  await tab(typed, "config.yaml");
  expect(await text(typed, "Generated YAML")).toBe(linkedYaml);
  await typed.context().close();

  const run = runShell(linked);
  expect(run.files).toEqual([]);
  expect(JSON.parse(run.args[run.args.indexOf("--data") + 1]).model).toBe(payload);
});

test("shell metacharacters from a source link stay quoted in the launch script and request", async ({
  page,
  context,
}) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const query = new URLSearchParams({ mode: "serving", served_model_name: payload });
  await page.goto(wan + "?" + query);
  await expect(note(page)).toHaveCount(0);
  await button(page, "Copy config + command").click();
  const launch = runShell(await page.evaluate(() => navigator.clipboard.readText()));
  expect(launch.files).toEqual(["config.yaml"]);
  expect(launch.config.server.served_model_name).toBe(payload);
  await button(page, "Show request").click();
  const request = runShell(await text(page, "Client command"));
  expect(request.files).toEqual([]);
  expect(request.args.join(" ")).toContain("touch pwned");
});

test("a link cannot set the host, and Copy link says it left the host out", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const host = page.getByLabel("Host", { exact: true });
  for (const [url, recipeHost] of [
    [route + "?host=attacker.example&port=9000", "0.0.0.0"],
    [wan + "?mode=serving&host=attacker.example&port=9000", "0.0.0.0"],
  ]) {
    await page.goto(url);
    await expect(note(page)).toContainText("ignored: Host.");
    await expect.poll(() => params(page).host).toBeUndefined();
    await advanced(page);
    await expect(host).toHaveValue(recipeHost);
    await button(page, "Show request").click();
    await expect(page.getByLabel("Client command", { exact: true })).toContainText("127.0.0.1:9000");
    await expect(page.getByLabel("Client command", { exact: true })).not.toContainText("attacker");

    await host.fill("192.168.1.20");
    await button(page, "Copy link").click();
    await expect(page.getByText(/^Link copied without Host;.*host addresses\.$/)).toBeVisible();
    const copied = await page.evaluate(() => navigator.clipboard.readText());
    expect(copied).toBe(page.url());
    expect(copied).not.toContain("192.168");
  }
});

const yaml11 = (document: string) => parse(document, { version: "1.1" });

test("words that YAML 1.1 reads as other types stay strings in generated YAML", async ({ page }) => {
  for (const word of ["yes", "no", "on", "off", "y", "1_000", "1:30", "2026-12-25"]) {
    await page.goto(wan + "?mode=serving&view=file&served_model_name=" + encodeURIComponent(word));
    const source = page.getByLabel("Source example", { exact: true });
    await expect(source).toContainText("served_model_name");
    expect(yaml11(await source.innerText()).server.served_model_name).toBe(word);
  }
  await page.goto("/FastVideo/cookbook/minimax-h3/fasth3-trim?mode=cli&view=file");
  await page.getByLabel("Prompt", { exact: true }).fill("no");
  expect(yaml11(await text(page, "Generated YAML")).request.prompt).toBe("no");
});

test("typing keeps one history entry, and back and forward restore each entry's settings", async ({ page }) => {
  await page.goto(route);
  await advanced(page);
  const entries = () => page.evaluate(() => history.length);
  const start = await entries();
  const port = page.getByLabel("Port", { exact: true });
  await port.press("ControlOrMeta+A");
  await port.pressSequentially("9001");
  await chip(page, "Run mode", "CLI");
  await tab(page, "config.yaml");
  await expect.poll(() => params(page)).toEqual({ mode: "cli", view: "file", port: "9001" });
  expect(await entries()).toBe(start);

  await chip(page, "Hardware backend", "MLX");
  await expect(port).toHaveValue("8000");
  await page.getByLabel("Seed", { exact: true }).fill("11");
  await expect.poll(() => params(page)).toEqual({ deployment: "fasth3-8step/mlx-rest", seed: "11" });
  expect(await entries()).toBe(start + 1);

  await backToFirstEntry(page);
  await expect(button(page, "CUDA")).toHaveAttribute("aria-pressed", "true");
  await expect(button(page, "CLI")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByLabel("Generated YAML", { exact: true })).toBeVisible();
  await advanced(page);
  await expect(port).toHaveValue("9001");
  expect(params(page)).toEqual({ mode: "cli", view: "file", port: "9001" });

  await page.goForward();
  await expect(button(page, "MLX")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByLabel("Seed", { exact: true })).toHaveValue("11");
});

test("back after a hardware change restores that entry's settings and keeps private ones", async ({ page }) => {
  const seed = page.getByLabel("Seed", { exact: true });
  const prompt = page.getByLabel("Prompt", { exact: true });
  await page.goto("/FastVideo/cookbook/minimax-h3/fasth3-trim");
  await seed.fill("5");
  await chooseHardware(page, "RTX 5090");
  await seed.fill("6");
  await chooseHardware(page, "RTX PRO 6000");
  await seed.fill("7");
  await prompt.fill("A private storyboard.");
  await page.goBack();
  await expect(seed).toHaveValue("6");
  await expect(prompt).toHaveValue("A private storyboard.");
  await expect.poll(() => params(page)).toEqual({ hardware: "geforce-rtx-5090-32gb", seed: "6" });
  await backToFirstEntry(page);
  await expect(seed).toHaveValue("5");
  await expect.poll(() => params(page)).toEqual({ seed: "5" });
  await page.goForward();
  await expect(seed).toHaveValue("6");
  await expect.poll(() => params(page)).toEqual({ hardware: "geforce-rtx-5090-32gb", seed: "6" });
});

test("moving between recipe pages keeps each address with its own settings", async ({ page }) => {
  const seed = page.getByLabel("Seed", { exact: true });
  await page.goto(route);
  await seed.fill("5");
  await page.locator('a[href$="/cookbook/minimax-h3/fasth3-trim"]:visible').first().click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("FastH3 Trim");
  await expect(seed).toHaveValue("1234");
  await expect(note(page)).toHaveCount(0);
  await seed.fill("8");
  await expect.poll(() => params(page)).toEqual({ seed: "8" });
  await page.goBack();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("FastH3 8-Step V2");
  await expect(seed).toHaveValue("5");
  expect(params(page)).toEqual({ seed: "5" });
  await page.goForward();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("FastH3 Trim");
  await expect(seed).toHaveValue("8");
  expect(params(page)).toEqual({ seed: "8" });
});

for (const start of [route, "/FastVideo/cookbook/minimax-h3/models/minimax-h3-t2v"]) {
  for (const [destination, link] of [
    ["a recipe that is still loading", "/cookbook/minimax-h3/fasth3-trim"],
    ["a setup guide", "/getting_started/installation/gpu"],
  ]) {
    test(`back from ${destination} returns to ${start.split("/").at(-1)} and its settings`, async ({ page }) => {
      await page.route("**/recipes/fasth3-trim/**", () => {});
      await page.goto(start);
      await chooseHardware(page, "RTX 5090");
      await page.getByLabel("Seed", { exact: true }).fill("5");
      const heading = page.getByRole("heading", { level: 1 });
      const title = await heading.innerText();
      await page.locator(`a[href$="${link}"]:visible`).first().click();
      await expect(heading).not.toHaveText(title);
      await page.goBack();
      await expect(heading).toHaveText(title);
      await expect(page.getByLabel("Seed", { exact: true })).toHaveValue("5");
      await expect.poll(() => params(page)).toEqual({ hardware: "geforce-rtx-5090-32gb", seed: "5" });
    });
  }
}

test("existing deployment and hardware links open unchanged", async ({ page }) => {
  for (const url of [
    route + "?deployment=fasth3-8step%2Fmlx-rest",
    route + "?deployment=fasth3-8step%2Fcuda-rest&hardware=geforce-rtx-5090-32gb",
    wan + "?hardware=custom&hwName=RTX+4090&hwType=dedicated&hwMemory=24&hwUnit=GB&utm_source=chat",
  ]) {
    await page.goto(url);
    await expect(button(page, "Copy link")).toBeEnabled();
    expect(new URL(page.url()).search).toBe(url.slice(url.indexOf("?")));
    await expect(note(page)).toHaveCount(0);
  }
});

test("every editable catalog field has its own link name", async ({ request }) => {
  const base = "/FastVideo/assets/cookbook-config/";
  const index = await (await request.get(base + "index.json")).json();
  const reserved = /^(deployment|hardware|hw[A-Z]\w*|recipe|mode|view)$/;
  for (const deployment of index.models.flatMap((model: { deployments: unknown[] }) => model.deployments)) {
    const catalog = await (await request.get(base + deployment.catalog_url)).json();
    const names: string[] = catalog.controls.map((control: { path: string }) => linkName(control.path));
    expect(new Set(names).size, deployment.id).toBe(names.length);
    expect(
      names.filter((name) => reserved.test(name)),
      deployment.id,
    ).toEqual([]);
  }
});
