/// <reference types="vite/client" />
import { useId, useState } from "react";
import { families, huggingFace } from "@/lib/fast-models";

export const client = "load";
const logos = import.meta.glob<string>("../components/home/logos/*.webp", {
  eager: true,
  query: "?url",
  import: "default",
});
const catalog = families.map((family) => ({
  ...family,
  checkpoints: family.models.flatMap((model) =>
    Object.entries(model.weights).map(([format, id]) => ({ id, name: model.name, format })),
  ),
}));
const local = (path: string) =>
  path.startsWith("https:") ? path : `${import.meta.env.BASE_URL.replace(/\/$/, "")}${path}`;

export default function FastModels() {
  const [family, setFamily] = useState("All models");
  const [query, setQuery] = useState("");
  const id = useId();
  const visible = catalog
    .map((group) => ({
      ...group,
      checkpoints: group.checkpoints.filter(
        ({ id, name, format }) =>
          (family === "All models" || family === group.name) &&
          `${group.name} ${name} ${format} ${id}`.toLowerCase().includes(query.trim().toLowerCase()),
      ),
    }))
    .filter((group) => group.checkpoints.length);
  const count = visible.reduce((total, group) => total + group.checkpoints.length, 0);
  return (
    <div className="models-page not-prose">
      <section className="model-families" aria-label="Model families">
        {families.map((group) => (
          <article className="model-family" key={group.name}>
            <a href={group.collection} className="model-family-visual" aria-label={`${group.name} collection`}>
              <span
                aria-hidden="true"
                style={{ maskImage: `url("${logos[`../components/home/logos/${group.logo}.webp`]}")` }}
              />
            </a>
            <div className="model-family-body">
              <h2>{group.name}</h2>
              <p>{group.summary}</p>
              <p className="model-family-detail">{group.models.map((model) => model.name).join(" · ")}</p>
              <div className="model-family-links">
                <a href={group.collection}>
                  Hugging Face <span aria-hidden="true">↗</span>
                </a>
                <a href={local(group.guide)}>
                  Recipes and setup <span aria-hidden="true">→</span>
                </a>
              </div>
            </div>
          </article>
        ))}
      </section>
      <section className="model-catalog" aria-labelledby="checkpoint-catalog">
        <header className="model-catalog-heading">
          <div>
            <h2 id="checkpoint-catalog">Browse checkpoints</h2>
            <p>Pick the checkpoint that matches your runtime.</p>
          </div>
          <a href="https://huggingface.co/collections/FastVideo/fasth3-v1">
            Earlier FastH3 releases <span aria-hidden="true">↗</span>
          </a>
        </header>
        <div className="model-catalog-controls">
          <div className="model-filters" role="group" aria-label="Filter by model family">
            {["All models", ...families.map((group) => group.name)].map((name) => (
              <button key={name} type="button" aria-pressed={family === name} onClick={() => setFamily(name)}>
                {name}
              </button>
            ))}
          </div>
          <div className="model-search">
            <label htmlFor={id}>Search checkpoints</label>
            <input
              id={id}
              type="search"
              placeholder="Name, family, or precision…"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </div>
        </div>
        <p className="model-result-count" role="status">
          {count} {count === 1 ? "checkpoint" : "checkpoints"}
        </p>
        {visible.map((group) => (
          <section className="model-checkpoints" key={group.name} aria-labelledby={`catalog-${group.name}`}>
            <h3 id={`catalog-${group.name}`}>{group.name}</h3>
            <ul>
              {group.checkpoints.map(({ id, name, format }) => (
                <li key={id}>
                  <div>
                    <a href={huggingFace(id)}>
                      {name}, {format}
                    </a>
                    <code>{id}</code>
                  </div>
                  <a className="model-checkpoint-link" href={huggingFace(id)} aria-label={`Open ${id} on Hugging Face`}>
                    Hugging Face <span aria-hidden="true">↗</span>
                  </a>
                </li>
              ))}
            </ul>
          </section>
        ))}
        {!count && (
          <div className="model-empty">
            <p>No checkpoints match these filters.</p>
            <button
              type="button"
              onClick={() => {
                setQuery("");
                setFamily("All models");
              }}
            >
              Clear filters
            </button>
          </div>
        )}
      </section>
    </div>
  );
}
