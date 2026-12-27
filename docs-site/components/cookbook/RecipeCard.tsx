import { sitePath, type DirectoryModel } from "@/lib/cookbook-pages";

/** One model in the catalog or on a family page. */
export default function RecipeCard({ model, badge }: { model: DirectoryModel; badge?: string }) {
  const platforms = model.platforms.map((platform) => (platform === "Apple Silicon" ? "Apple silicon" : platform));
  return (
    <a className="recipe-card" href={sitePath(model.path)}>
      <span className="recipe-card-top">
        <img src={sitePath(`/assets/logos/${model.logo}.webp`)} alt="" width="32" height="32" />
        <span className="recipe-card-kicker">{model.provider}</span>
        {badge ? <span className="recipe-badge">{badge}</span> : null}
      </span>
      <h3 className="recipe-card-title">{model.title}</h3>
      <p className="recipe-card-description">{model.description}</p>
      <span className="recipe-card-footer">
        <span>{model.task}</span>
        <span>{platforms.join(", ")}</span>
      </span>
    </a>
  );
}
