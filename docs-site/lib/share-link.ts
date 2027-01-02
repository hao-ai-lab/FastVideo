import type { Value } from "./cookbook";

/**
 * Recipe settings in the page URL. A link carries what differs from the recipe, under short names.
 * Links are untrusted: a value is accepted only when the recipe still has that setting and the text fits it.
 */
export interface Setting {
  name: string;
  label: string;
  type: "number" | "boolean" | "string";
  baseline?: Value;
  choices?: Value[];
  nullable?: boolean;
}

interface PageState {
  recipe?: string;
  mode?: string;
  file: boolean;
}

/** Free text is private unless listed here, so a new prompt or path field never reaches a link by default. */
const SHARED_TEXT = new Set(["served_model_name"]);
const PATH_PREFIX =
  /^(default_request\.(sampling\.)?|generator\.(engine\.|pipeline\.(experimental\.|components\.)?)?|server\.|streaming\.)/;
const MODE_NAMES: Record<string, string> = { sdk: "sdk", inference: "cli", serving: "serving" };
const PAGE_KEYS = ["recipe", "mode", "view"];
const OUTSIDE_KEYS = /^(deployment|hardware|hw[A-Z]\w*|utm_\w+|fbclid|gclid|ref)$/;
const NUMBER = /^-?\d+(\.\d+)?(e[+-]?\d+)?$/i;
const LOCAL_PATH = /^\s*([.~/]|[a-z]:\/|file:)|\\/i;
const SECRET =
  /\b(sk|pk|rk)[-_][\w-]{8,}|hf_\w{8,}|gh[pousr]_\w{8,}|github_pat_|AKIA[0-9A-Z]{12}|AIza[\w-]{20}|xox[abprs]-|eyJ[\w-]{8,}\.|(key|token|secret|password)\s*[=:]|bearer\s|\b(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]{24,}/i;

export const linkName = (path: string) => path.replace(PATH_PREFIX, "");

function privateText(text: string) {
  return text.length > 128 || /[\u0000-\u001f\u007f]/.test(text) || LOCAL_PATH.test(text) || SECRET.test(text);
}

function decode(setting: Setting, text: string): Value | undefined {
  if (setting.choices) return setting.choices.find((choice) => String(choice) === text);
  if (setting.nullable && text === "null") return null;
  if (setting.type === "boolean") return text === "true" ? true : text === "false" ? false : undefined;
  if (setting.type === "number") {
    const number = Number(text);
    const exact = Number.isFinite(number) && (!Number.isInteger(number) || Number.isSafeInteger(number));
    return NUMBER.test(text) && exact ? number : undefined;
  }
  return SHARED_TEXT.has(setting.name) && !privateText(text) ? text : undefined;
}

/** The URL text for a value, or undefined when it must stay out of links. */
export function encode(setting: Setting, value: Value): string | undefined {
  const text = String(value);
  return decode(setting, text) === value ? text : undefined;
}

export function readSettings(search: URLSearchParams, settings: Setting[]) {
  const values = new Map<string, Value>();
  const ignored: string[] = [];
  for (const key of new Set(search.keys())) {
    if (OUTSIDE_KEYS.test(key) || PAGE_KEYS.includes(key)) continue;
    const setting = settings.find((item) => item.name === key);
    const value = setting && decode(setting, search.get(key)!);
    if (value === undefined) ignored.push(setting?.label ?? "");
    else if (value !== setting!.baseline) values.set(key, value);
  }
  return { values, ignored };
}

export function readPage(search: URLSearchParams, modes: string[], recipes: string[] = []) {
  const ignored: string[] = [];
  const mode = modes.find((entry) => MODE_NAMES[entry] === search.get("mode"));
  const file = search.get("view") === "file";
  if (search.has("recipe") && !recipes.includes(search.get("recipe")!)) ignored.push("recipe variant");
  if (search.has("mode") && !mode) ignored.push("run mode");
  if (search.has("view") && !file) ignored.push("output tab");
  return { mode, file, ignored };
}

/** Removes everything a recipe link added, leaving the deployment, hardware and tracking parameters. */
export function clearLink(url: URL) {
  for (const key of [...url.searchParams.keys()]) if (!OUTSIDE_KEYS.test(key)) url.searchParams.delete(key);
}

/** Writes the page state into `url` and returns the labels of changed settings that links never carry. */
export function writeLink(url: URL, page: PageState, settings: Setting[], values: Map<string, Value>) {
  clearLink(url);
  if (page.recipe) url.searchParams.set("recipe", page.recipe);
  if (page.mode) url.searchParams.set("mode", MODE_NAMES[page.mode]);
  if (page.file) url.searchParams.set("view", "file");
  const omitted: string[] = [];
  for (const setting of settings) {
    const value = values.get(setting.name);
    if (value === undefined || value === setting.baseline) continue;
    const text = encode(setting, value);
    if (text === undefined) omitted.push(setting.label);
    else url.searchParams.set(setting.name, text);
  }
  return omitted;
}

export function replaceUrl(url: URL) {
  if (url.href === window.location.href) return;
  try {
    window.history.replaceState(window.history.state, "", url);
  } catch {
    // Safari limits how often the address can change. "Copy link" builds its own URL, so it stays complete.
  }
}

/**
 * The docs router ignores the stateless history entries that recipe pages push, so Back onto one from another
 * page would leave that page on screen. Registered once per document, this loads the page the address names.
 */
if (typeof window !== "undefined") {
  let shown = window.location.pathname;
  document.addEventListener("astro:after-swap", () => (shown = window.location.pathname));
  window.addEventListener("popstate", (event) => {
    if (!event.state && window.location.pathname !== shown) window.location.reload();
  });
}

const list = (items: string[]) => new Intl.ListFormat("en").format(items);

export function ignoredNote(ignored: string[]) {
  if (!ignored.length) return "";
  const named = ignored.filter(Boolean);
  const unknown = ignored.length - named.length;
  if (unknown) named.push(`${unknown} unrecognized ${unknown === 1 ? "setting" : "settings"}`);
  return `Part of this link was not valid for this recipe and was ignored: ${list(named)}.`;
}

export function copiedNote(omitted: string[]) {
  return omitted.length
    ? `Link copied without ${list(omitted)}; links never carry prompts, local paths, keys or host addresses.`
    : "Copied link.";
}
