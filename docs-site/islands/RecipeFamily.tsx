import RecipeCard from "@/components/cookbook/RecipeCard";
import { modelDirectory, sitePath } from "@/lib/cookbook-pages";

/** Family runbooks link to the same model pages as the cookbook catalog. */
export default function RecipeFamily({ family }: { family: string }) {
  const models = modelDirectory.filter(
    (model) =>
      !model.hidden &&
      (model.recipes.some((recipe) => recipe.family === family) ||
        (family === "minimax_h3" && (model.family === "FastH3" || model.familyPath === "/cookbook/minimax-h3"))),
  );
  return (
    <div className="recipe-directory not-prose">
      <a className="recipe-back" href={sitePath("/cookbook")}>
        ← All recipes
      </a>
      <div className="recipe-card-grid">
        {models.map((model) => (
          <RecipeCard key={model.id} model={model} />
        ))}
      </div>
    </div>
  );
}
