import { useEffect, useRef, useState } from "react";
import { modelDirectory, recipePages, recentlyAdded, sitePath } from "@/lib/cookbook-pages";
import type { Index } from "@/lib/cookbook";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import RecipeCard from "@/components/cookbook/RecipeCard";

export const client = "load";

const FASTH3_SECTION = new Set(["fasth3-omniref", "fasth3-8step", "fasth3-4step", "fasth3-trim", "fasth3-omniref-mlx"]);

async function followDeployment() {
  if (!new URL(window.location.href).searchParams.has("deployment")) return;
  const { api, deploymentFromUrl, indexUrl } = await import("@/lib/cookbook");
  const requested = deploymentFromUrl();
  const { models } = (await api.loadIndex(indexUrl())) as Index;
  const model = models.find(({ deployments }) => deployments.some(({ id }) => id === requested));
  const page = recipePages.find(({ id }) => id === model?.id);
  if (page) window.location.replace(`${sitePath(page.path)}${window.location.search}`);
}

/** Every recipe, with search and filters. It loads none of the recipe editor. */
export default function CookbookDirectory() {
  useEffect(() => {
    followDeployment().catch(() => {});
  }, []);
  const [initial] = useState(() =>
    typeof window === "undefined" ? new URLSearchParams() : new URL(window.location.href).searchParams,
  );
  const [query, setQuery] = useState(initial.get("q") ?? "");
  const [category, setCategory] = useState(initial.get("category") ?? "All models");
  const [family, setFamily] = useState(initial.get("family") ?? "All families");
  const [runtime, setRuntime] = useState(initial.get("runtime") ?? "all");
  const [task, setTask] = useState(initial.get("task") ?? "All tasks");
  const directory = useRef<HTMLDivElement>(null);
  // The server-rendered controls take input before this component is interactive.
  useEffect(() => {
    const restore = (label: string, untouched: string, apply: (value: string) => void) => {
      const value = directory.current?.querySelector<HTMLInputElement>(`[aria-label="${label}"]`)?.value;
      if (value && value !== untouched) apply(value);
    };
    restore("Search recipes", "", setQuery);
    restore("Model family", "All families", setFamily);
    restore("Task", "All tasks", setTask);
    restore("Runtime", "all", setRuntime);
  }, []);
  useEffect(() => {
    const url = new URL(window.location.href);
    const search = url.searchParams;
    const set = (key: string, value: string | undefined) => {
      if (value) search.set(key, value);
      else search.delete(key);
    };
    set("q", query.trim() || undefined);
    set("category", category === "All models" ? undefined : category);
    set("family", family === "All families" ? undefined : family);
    set("runtime", runtime === "all" ? undefined : runtime);
    set("task", task === "All tasks" ? undefined : task);
    window.history.replaceState(null, "", url);
  }, [category, family, query, runtime, task]);
  const runtimeMatches = (platforms: string[]) => {
    if (runtime === "cuda") return platforms.includes("NVIDIA");
    if (runtime === "mlx") return platforms.includes("Apple Silicon");
    return true;
  };
  const visible = modelDirectory.filter(
    (model) =>
      !model.hidden &&
      (category === "All models" || model.category === category) &&
      (family === "All families" || model.family === family) &&
      (task === "All tasks" || model.task === task) &&
      runtimeMatches(model.platforms) &&
      `${model.title} ${model.family} ${model.tags.join(" ")} ${model.description}`
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
  );
  function clear() {
    setQuery("");
    setCategory("All models");
    setFamily("All families");
    setRuntime("all");
    setTask("All tasks");
  }
  const fastH3 = visible.filter((model) => FASTH3_SECTION.has(model.id));
  const recent = visible.filter((model) => !FASTH3_SECTION.has(model.id) && recentlyAdded(model.model));
  const rest = visible.filter((model) => !FASTH3_SECTION.has(model.id) && !recentlyAdded(model.model));
  const inFamily = (name: string) => rest.filter((model) => model.family === name).length;
  const families = [...new Set(rest.map((model) => model.family))].filter((name) => inFamily(name) > 2);
  const others = rest.filter((model) => !families.includes(model.family));
  const filtered =
    !!query.trim() ||
    category !== "All models" ||
    family !== "All families" ||
    runtime !== "all" ||
    task !== "All tasks";
  const categoryCount = (value: string) =>
    modelDirectory.filter((model) => !model.hidden && (value === "All models" || model.category === value)).length;
  return (
    <div ref={directory} className="cookbook not-prose recipe-directory">
      <div className="recipe-directory-tools">
        <div className="recipe-family-filters" aria-label="Filter recipes by category">
          {["All models", "Video", "Image", "Audio", "World"].map((value) => (
            <button
              key={value}
              type="button"
              aria-pressed={category === value}
              onClick={() => {
                setCategory(value);
                setFamily("All families");
              }}
            >
              {value}
              <span className="recipe-filter-count" aria-hidden="true">
                {categoryCount(value)}
              </span>
            </button>
          ))}
        </div>
        <Input
          aria-label="Search recipes"
          type="search"
          placeholder="Search models…"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </div>
      <div className="recipe-directory-subbar">
        <p role="status">
          {visible.length} {visible.length === 1 ? "model" : "models"}
          {runtime !== "all" ? ` · ${runtime === "mlx" ? "MLX" : "CUDA"} only` : ""}
          {task !== "All tasks" ? ` · ${task}` : ""}
          {filtered && visible.length ? (
            <button type="button" className="recipe-clear" onClick={clear}>
              Reset filters
            </button>
          ) : null}
        </p>
        <div className="recipe-directory-selects">
          <label>
            <span>Family</span>
            <select aria-label="Model family" value={family} onChange={(event) => setFamily(event.target.value)}>
              <option>All families</option>
              {[
                ...new Set(
                  modelDirectory
                    .filter((model) => category === "All models" || model.category === category)
                    .map((model) => model.family),
                ),
              ].map((value) => (
                <option key={value}>{value}</option>
              ))}
            </select>
          </label>
          <label>
            <span>Task</span>
            <select aria-label="Task" value={task} onChange={(event) => setTask(event.target.value)}>
              <option>All tasks</option>
              {[...new Set(modelDirectory.map((model) => model.task))].sort().map((value) => (
                <option key={value}>{value}</option>
              ))}
            </select>
          </label>
          <label>
            <span>Runtime</span>
            <select aria-label="Runtime" value={runtime} onChange={(event) => setRuntime(event.target.value)}>
              <option value="all">All runtimes</option>
              <option value="cuda">CUDA</option>
              <option value="mlx">MLX</option>
            </select>
          </label>
        </div>
      </div>
      {fastH3.length ? (
        <section className="recipe-section" aria-labelledby="recipe-fasth3-heading">
          <header className="recipe-section-head">
            <h2 id="recipe-fasth3-heading">FastH3</h2>
          </header>
          <div className="recipe-card-grid">
            {fastH3.map((model) => (
              <RecipeCard key={model.id} model={model} />
            ))}
          </div>
        </section>
      ) : null}
      {recent.length ? (
        <section className="recipe-section" aria-labelledby="recipe-new-heading">
          <header className="recipe-section-head">
            <h2 id="recipe-new-heading">New</h2>
          </header>
          <div className="recipe-card-grid">
            {recent.map((model) => (
              <RecipeCard key={model.id} model={model} badge="New" />
            ))}
          </div>
        </section>
      ) : null}
      {families.map((name) => {
        const members = rest.filter((model) => model.family === name);
        return (
          <section className="recipe-section" key={name} aria-label={name}>
            <header className="recipe-section-head">
              <h2>{name}</h2>
              <a href={sitePath(members[0].familyPath)}>Setup and troubleshooting</a>
            </header>
            <div className="recipe-card-grid">
              {members.map((model) => (
                <RecipeCard key={model.id} model={model} />
              ))}
            </div>
          </section>
        );
      })}
      {others.length ? (
        <section className="recipe-section" aria-labelledby="recipe-more-heading">
          <header className="recipe-section-head">
            <h2 id="recipe-more-heading">{families.length ? "More models" : "Models"}</h2>
          </header>
          <div className="recipe-card-grid">
            {others.map((model) => (
              <RecipeCard key={model.id} model={model} />
            ))}
          </div>
        </section>
      ) : null}
      {!visible.length ? (
        <div className="recipe-empty">
          <h2>No matching recipes</h2>
          <p>Clear a filter or choose a different runtime.</p>
          <Button variant="outline" onClick={clear}>
            Clear filters
          </Button>
        </div>
      ) : null}
    </div>
  );
}
