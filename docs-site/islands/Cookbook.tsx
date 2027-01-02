import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Tabs } from "radix-ui";
import { modelDirectory, recipePages, sitePath, type DirectoryModel } from "@/lib/cookbook-pages";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import SourceRecipe from "./SourceRecipe";
import HardwarePicker from "@/components/cookbook/HardwarePicker";
import ModelHeader from "@/components/cookbook/ModelHeader";
import RecipeFacts from "@/components/cookbook/RecipeFacts";
import { assessRecipe, assessWeightsRecipe, useCapacityModel, weightsFor } from "@/lib/capacity";
import { configAndLaunch, inferenceOutput, sdkCommand } from "@/lib/cookbook-commands";
import {
  gpuCountFrom,
  readHardwareSelection,
  resolveHardware,
  singleGpuDevice,
  useHardwareCatalog,
  writeHardwareSelection,
  type HardwareSelection,
} from "@/lib/hardware";
import {
  clearLink,
  copiedNote,
  encode,
  ignoredNote,
  linkName,
  readPage,
  readSettings,
  replaceUrl,
  writeLink,
  type Setting,
} from "@/lib/share-link";
import {
  api,
  deploymentFromUrl,
  guideUrl,
  indexUrl,
  parseField,
  types,
  type Catalog,
  type Field,
  type Index,
  type Result,
  type Value,
} from "@/lib/cookbook";

export const client = "load";

function groupTitle(path: string) {
  const titles: Record<string, string> = {
    server: "Server",
    "generator.engine": "GPU resources",
    generator: "Checkpoint settings",
    "generator.engine.parallelism": "Parallelism",
    "generator.engine.offload": "CPU offload",
    "generator.engine.compile": "Compilation",
    "default_request.sampling": "Request defaults",
    "generator.pipeline.experimental": "Decoder",
    "generator.pipeline.components": "Encoder",
    streaming: "Streaming",
  };
  return titles[path] ?? path.split(".").at(-1)?.replaceAll("_", " ");
}

/** Short chip labels for component choices whose values are file paths. */
const CHOICE_LABELS: Record<string, Record<string, string>> = {
  "generator.pipeline.experimental.h3_vae_nvfp4_decoder": {
    null: "Original",
    "./fasth3-nvfp4-vae/quality-36L/decoder-nvfp4.safetensors": "NVFP4 36L · quality",
    "./fasth3-nvfp4-vae/fast-8L/decoder-nvfp4.safetensors": "NVFP4 8L · fast",
  },
  "generator.pipeline.components.text_encoder_weights": {
    null: "Bundled",
    "./fasth3-nvfp4-encoder/text_encoder": "NVFP4 encoder",
  },
};

function choiceLabel(path: string, choice: Value) {
  const label = CHOICE_LABELS[path]?.[String(choice)];
  if (label) return label;
  return typeof choice === "boolean" ? (choice ? "On" : "Off") : String(choice);
}

function errorText(error: unknown) {
  return error instanceof Error ? error.message : "Unable to load this recipe.";
}

function runModes(catalog: Catalog) {
  const servingOnly =
    catalog.runtime.backend === "mlx" || catalog.runtime.interface === "websocket" || catalog.workload === "v2v";
  return servingOnly ? ["serving"] : ["sdk", "inference", "serving"];
}

function isAdvanced(path: string) {
  return path.startsWith("server.") || path.startsWith("streaming.") || path.includes(".parallelism.");
}

function fieldSetting(field: Field): Setting {
  const kind = types(field.schema);
  return {
    name: linkName(field.path),
    label: field.schema.title ?? linkName(field.path),
    type: kind.includes("boolean")
      ? "boolean"
      : kind.includes("integer") || kind.includes("number")
        ? "number"
        : "string",
    baseline: field.value,
    choices: field.schema.enum,
    nullable: kind.includes("null"),
  };
}

/** Applies edits in the recipe's field order, so the same settings always produce the same YAML. */
function inFieldOrder(catalog: Catalog, edits: Record<string, Value>) {
  return Object.fromEntries(
    catalog.controls.filter(({ path }) => Object.hasOwn(edits, path)).map(({ path }) => [path, edits[path]]),
  );
}

/** Drops edits until the shared resolver accepts the rest, so links follow the same rules as typed values. */
function acceptEdits(catalog: Catalog, edits: Record<string, Value>) {
  const accepted = { ...edits };
  const refused: string[] = [];
  while (Object.keys(accepted).length) {
    try {
      api.resolveConfig(catalog, accepted);
      break;
    } catch (error) {
      const { path, errors } = error as { path?: string; errors?: { params?: { relatedPaths?: string[] } }[] };
      const culprit =
        [path, ...(errors?.[0]?.params?.relatedPaths ?? [])].find((key) => key && Object.hasOwn(accepted, key)) ??
        Object.keys(accepted).at(-1)!;
      delete accepted[culprit];
      refused.push(culprit);
    }
  }
  return { accepted, refused };
}

function readCatalogLink(catalog: Catalog) {
  const search = new URL(window.location.href).searchParams;
  const fields = api.getOptions(catalog);
  const settings = fields.map(fieldSetting);
  const { values, ignored } = readSettings(search, settings);
  const { accepted, refused } = acceptEdits(
    catalog,
    Object.fromEntries(
      fields
        .filter((field) => values.has(linkName(field.path)))
        .map((field) => [field.path, values.get(linkName(field.path))!]),
    ),
  );
  const page = readPage(search, runModes(catalog));
  const deployment = deploymentFromUrl();
  return {
    edits: accepted,
    mode: page.mode ?? "serving",
    tab: page.file ? "yaml" : "commands",
    note: ignoredNote([
      ...(deployment && deployment !== catalog.id ? ["hardware backend"] : []),
      ...page.ignored,
      ...ignored,
      ...refused.map((path) => settings[fields.findIndex((field) => field.path === path)].label),
    ]),
  };
}

function FieldControl({
  field,
  edits,
  update,
  failure,
}: {
  field: Field;
  edits: Record<string, Value>;
  update: (path: string, raw: string | undefined, field: Field) => void;
  failure?: string;
}) {
  const id = useId();
  const kind = types(field.schema);
  const changed = Object.hasOwn(edits, field.path);
  const value = changed ? edits[field.path] : field.value;
  const label = field.schema.title ?? field.path;
  const choices = field.schema.enum ?? (kind.includes("boolean") ? [true, false] : undefined);
  const nullable = kind.includes("null");
  // Keep unfinished numeric and JSON input visible while output is invalid.
  const [raw, setRaw] = useState<string | undefined>();
  const displayed = raw ?? (value == null ? "" : typeof value === "string" ? value : JSON.stringify(value));
  const props = {
    id,
    "aria-describedby": `${id}-hint${failure ? ` ${id}-error` : ""}`,
    "aria-invalid": !!failure,
  };
  function edit(text: string) {
    setRaw(text);
    update(field.path, text, field);
  }
  return (
    <div className="matrix-field">
      <div className="matrix-field-label">
        {choices ? <span>{label}</span> : <label htmlFor={id}>{label}</label>}
        {changed && (
          <button
            type="button"
            aria-label={`Use baseline for ${label}`}
            onClick={() => {
              setRaw(undefined);
              update(field.path, undefined, field);
            }}
          >
            Reset
          </button>
        )}
      </div>
      {choices ? (
        <div role="group" aria-label={label} className="option-chips">
          {value === undefined && !choices.some((choice) => choice === null) && (
            <button type="button" aria-pressed={!changed} onClick={() => update(field.path, undefined, field)}>
              Default
            </button>
          )}
          {choices.map((choice) => (
            <button
              key={JSON.stringify(choice)}
              type="button"
              aria-pressed={value === choice || (value === undefined && choice === null)}
              onClick={() => update(field.path, JSON.stringify(choice), field)}
            >
              {choice === null ? (CHOICE_LABELS[field.path]?.null ?? "Default") : choiceLabel(field.path, choice)}
            </button>
          ))}
        </div>
      ) : kind.includes("object") || kind.includes("array") ? (
        <Textarea
          {...props}
          value={displayed}
          onChange={(event) => edit(event.target.value)}
          placeholder="Inherited; enter JSON"
        />
      ) : (
        <div className={field.path === "generator.engine.num_gpus" ? "resource-stepper" : ""}>
          {field.path === "generator.engine.num_gpus" && (
            <button
              type="button"
              aria-label="Remove a GPU"
              disabled={Number(value) <= (field.schema.minimum ?? 1)}
              onClick={() => edit(String(Number(value) - 1))}
            >
              −
            </button>
          )}
          <Input
            {...props}
            type={kind.includes("integer") || kind.includes("number") ? "number" : "text"}
            value={displayed}
            placeholder={value === undefined ? "Inherited" : value === null ? "null" : ""}
            min={field.schema.minimum}
            max={field.schema.maximum}
            step={field.schema.multipleOf ?? (kind.includes("integer") ? 1 : "any")}
            onChange={(event) => edit(event.target.value)}
          />
          {field.path === "generator.engine.num_gpus" && (
            <button
              type="button"
              aria-label="Add a GPU"
              disabled={Number(value) >= (field.schema.maximum ?? Infinity)}
              onClick={() => edit(String(Number(value) + 1))}
            >
              +
            </button>
          )}
        </div>
      )}
      {nullable && !choices && (
        <button
          className="matrix-null"
          type="button"
          aria-label={`Set ${label} to null`}
          onClick={() => {
            setRaw(undefined);
            update(field.path, "null", { ...field, schema: { ...field.schema, enum: [null] } });
          }}
        >
          Use null
        </button>
      )}
      <p id={`${id}-hint`} className="matrix-note">
        {field.schema.description}
        {value === undefined ? " Inherited from the runtime." : ""}
      </p>
      {failure && (
        <p id={`${id}-error`} className="matrix-field-error" role="alert">
          {failure}
        </p>
      )}
    </div>
  );
}

function Editor({
  catalog,
  deployments,
  selectRuntime,
}: {
  catalog: Catalog;
  deployments: Index["models"][number]["deployments"];
  selectRuntime: (id: string) => void;
}) {
  const [link] = useState(() => readCatalogLink(catalog));
  const [pagePath] = useState(() => window.location.pathname);
  const [linkNote, setLinkNote] = useState(link.note);
  const [advanced, setAdvanced] = useState(() => Object.keys(link.edits).some(isAdvanced));
  const [runMode, setRunMode] = useState(link.mode);
  const [sourceImage, setSourceImage] = useState("");
  const sourceImageId = useId();
  const [showEnv, setShowEnv] = useState(false);
  const [showClient, setShowClient] = useState(false);
  const [outputTab, setOutputTab] = useState(link.tab);
  const [hardware, setHardware] = useState<HardwareSelection>(() =>
    readHardwareSelection(new URL(window.location.href).searchParams),
  );
  const hardwareCatalog = useHardwareCatalog();
  const [edits, setEdits] = useState<Record<string, Value>>(link.edits);
  const [parseErrors, setParseErrors] = useState<Record<string, string>>({});
  const [reset, setReset] = useState(0);
  const [notice, setNotice] = useState("");
  let result: Result | undefined;
  let output: ReturnType<typeof inferenceOutput> | undefined;
  let failure = "";
  let failedPath: string | undefined;
  try {
    if (Object.keys(parseErrors).length) throw new Error("Correct the highlighted fields to generate a configuration.");
    result = api.resolveConfig(catalog, inFieldOrder(catalog, edits));
    output =
      runMode === "serving" ? result : inferenceOutput(result, catalog.workload === "i2v" ? sourceImage : undefined);
  } catch (error) {
    failure = errorText(error);
    failedPath = (error as { path?: string }).path;
  }
  const fields = api.getOptions(catalog, catalog.base_config, edits);
  const launchCommand =
    output &&
    (runMode === "sdk"
      ? output.command.replace(/fastvideo generate --config config\.yaml$/, sdkCommand)
      : output.command);
  const groups = [...new Set(fields.map((field) => field.path.split(".").slice(0, -1).join(".")))];
  function update(path: string, raw: string | undefined, field: Field) {
    setNotice("");
    let next = { ...edits };
    const errors = { ...parseErrors };
    delete errors[path];
    if (raw === undefined) delete next[path];
    else {
      try {
        next[path] = parseField(field, raw);
      } catch {
        errors[path] = "Enter a valid number or JSON value for this field.";
      }
    }
    const decoderPath = "generator.pipeline.experimental.h3_vae_nvfp4_decoder";
    const backendPath = "generator.pipeline.experimental.video_decode_backend";
    if (path === backendPath && next[path] === "taeh3" && fields.some((field) => field.path === decoderPath)) {
      next[decoderPath] = null;
      delete errors[decoderPath];
      setNotice("TAEH3 selected. The NVFP4 decoder override was cleared.");
    }
    if (path === decoderPath && next[path] && fields.some((field) => field.path === backendPath)) {
      next[backendPath] = "h3-vae";
      delete errors[backendPath];
      setNotice("H3 VAE selected for the NVFP4 decoder.");
    }
    if (path === GPU_COUNT_PATH && typeof next[path] === "number") {
      const fitted = fitParallelism(fields, next, next[path] as number);
      if (fitted !== next) {
        next = fitted;
        for (const key of Object.keys(errors)) if (key.includes("parallelism")) delete errors[key];
        setReset(reset + 1);
        setNotice(`Parallelism set to automatic for ${next[path]} ${next[path] === 1 ? "GPU" : "GPUs"}.`);
      }
    }
    setEdits(next);
    setParseErrors(errors);
  }
  async function copy(
    text: string,
    message = "Copied to clipboard.",
    failed = "Copy failed. Select and copy the text below.",
  ) {
    try {
      await navigator.clipboard.writeText(text);
      setNotice(message);
    } catch {
      setNotice(failed);
    }
  }
  function shareLink() {
    const url = new URL(window.location.href);
    if (url.searchParams.has("deployment")) url.searchParams.set("deployment", catalog.id);
    const { accepted } = acceptEdits(
      catalog,
      Object.fromEntries(Object.entries(edits).filter(([path]) => !parseErrors[path])),
    );
    const omitted = writeLink(
      url,
      { mode: runMode === "serving" ? undefined : runMode, file: outputTab === "yaml" },
      api.getOptions(catalog).map(fieldSetting),
      new Map(Object.entries(accepted).map(([path, value]) => [linkName(path), value])),
    );
    return { url, omitted };
  }
  function copyLink() {
    const { url, omitted } = shareLink();
    if (sourceImage && runMode !== "serving") omitted.push("Source image path");
    replaceUrl(url);
    copy(url.href, copiedNote(omitted), "Copy failed. Copy the address from your browser instead.");
  }
  useEffect(() => replaceUrl(shareLink().url), [edits, parseErrors, runMode, outputTab]);
  function download() {
    if (!output) return;
    const url = URL.createObjectURL(new Blob([output.yaml], { type: "application/yaml" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "config.yaml";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setNotice("Downloaded config.yaml.");
  }
  const mlx = catalog.runtime.backend === "mlx";
  const hardwareRecord = resolveHardware(hardware, hardwareCatalog.records);
  const gpuCount = gpuCountFrom(result?.config);
  const model = modelDirectory.find((model) => model.id === catalog.id.split("/")[0])!;
  const capacityModel = useCapacityModel(model.id);
  const weights = weightsFor(model.id);
  const memory =
    result && !failure
      ? hardwareRecord
        ? capacityModel.status === "error"
          ? { status: "unknown" as const, reason: `Memory data could not load. ${capacityModel.error}` }
          : capacityModel.model
            ? assessRecipe({
                model: capacityModel.model,
                example: { workload: catalog.workload, env: catalog.env },
                hardware: hardwareRecord,
                config: result.config,
                budgetGb: hardwareRecord.usable_budget_gb,
                hostGb: hardwareRecord.host_ram_gb,
              })
            : catalog.runtime.backend === "mlx" && capacityModel.status !== "loading"
              ? {
                  status: "unknown" as const,
                  reason: "MLX checkpoints use a different precision and load pattern; memory is not estimated.",
                }
              : capacityModel.status !== "loading" && weights
                ? assessWeightsRecipe({
                    weights,
                    config: result.config,
                    hardware: hardwareRecord,
                    budgetGb: hardwareRecord.usable_budget_gb,
                  })
                : {
                    status: "unknown" as const,
                    reason:
                      capacityModel.status === "loading"
                        ? "Loading the memory estimate."
                        : "No capacity model ships for this checkpoint.",
                  }
        : { status: "unknown" as const, reason: "Select a device to estimate memory for this recipe." }
      : undefined;
  const renderField = (field: Field) => (
    <FieldControl
      key={`${reset}-${field.path}`}
      field={field}
      edits={edits}
      update={update}
      failure={parseErrors[field.path] || (field.path === failedPath ? failure : undefined)}
    />
  );
  function chooseHardware(selection: HardwareSelection) {
    setHardware(selection);
    const url = new URL(window.location.href);
    writeHardwareSelection(url, selection);
    window.history.pushState(null, "", url);
    const record = resolveHardware(selection, hardwareCatalog.records);
    const countField = fields.find((field) => field.path === GPU_COUNT_PATH);
    if (record && countField && singleGpuDevice(record) && gpuCount > 1) {
      setEdits(fitParallelism(fields, { ...edits, [GPU_COUNT_PATH]: 1 }, 1));
      setParseErrors(Object.fromEntries(Object.entries(parseErrors).filter(([path]) => !path.includes("parallelism"))));
      setReset(reset + 1);
      setNotice(`Set to 1 GPU for ${record.name}. Raise GPU count if this machine has more.`);
    }
  }
  useEffect(() => {
    const restore = () => {
      if (window.location.pathname !== pagePath) return;
      const requested = deploymentFromUrl();
      const shown = deployments.find((deployment) => deployment.id === requested) ?? deployments[0];
      if (shown?.id !== catalog.id) return;
      const next = readCatalogLink(catalog);
      const settings = new Map(api.getOptions(catalog).map((field) => [field.path, fieldSetting(field)]));
      setHardware(readHardwareSelection(new URL(window.location.href).searchParams));
      setEdits((current) => ({
        ...Object.fromEntries(
          Object.entries(current).filter(([path, value]) => encode(settings.get(path)!, value) === undefined),
        ),
        ...next.edits,
      }));
      setRunMode(next.mode);
      setOutputTab(next.tab);
      setLinkNote(next.note);
      setParseErrors({});
      setReset((count) => count + 1);
      setNotice("");
    };
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, [catalog, deployments]);
  const videoInput = catalog.workload === "v2v";
  const modes = runModes(catalog);
  const modeNote = mlx
    ? "Apple Silicon runs through the native MLX server in this recipe. There is no CUDA CLI or Python SDK launch for this deployment."
    : catalog.runtime.interface === "websocket"
      ? "This deployment uses the native WebSocket server. Only serving is recorded for it."
      : videoInput
        ? "This deployment needs a draft video. Send it to the server as video_reference; generated CLI and Python SDK configs cannot carry it yet."
        : "";
  const advancedGroups = groups.filter(
    (group) => group === "server" || group.includes("parallelism") || group.startsWith("streaming"),
  );
  const standardGroups = groups.filter((group) => group !== "generator.engine" && !advancedGroups.includes(group));
  const groupFields = (group: string) =>
    fields.filter((field) => field.path.split(".").slice(0, -1).join(".") === group);
  return (
    <>
      <ModelHeader
        model={model}
        actions={
          <>
            <Button
              variant="outline"
              disabled={!output}
              onClick={() => output && copy(output.yaml, "Copied config.yaml.")}
            >
              Copy YAML
            </Button>
            <Button disabled={!output} onClick={download}>
              Download YAML
            </Button>
          </>
        }
      />
      {
        <div className="recipe-run-modes option-chips" role="group" aria-label="Run mode">
          {modes.map((mode) => (
            <button
              type="button"
              key={mode}
              aria-pressed={runMode === mode}
              onClick={() => {
                setRunMode(mode);
                setNotice("");
              }}
            >
              {mode === "sdk" ? "Python SDK" : mode === "inference" ? "CLI" : "Serving"}
            </button>
          ))}
        </div>
      }
      {modeNote && <p className="recipe-mode-note">{modeNote}</p>}
      {linkNote && (
        <p className="recipe-mode-note recipe-link-note" role="status">
          {linkNote}
        </p>
      )}
      <section className="recipe-command-box" aria-label="Generated configuration">
        <Tabs.Root value={outputTab} onValueChange={setOutputTab}>
          <div className="recipe-command-toolbar">
            <div className="recipe-command-tools">
              <button
                type="button"
                disabled={!output}
                onClick={() =>
                  output && copy(configAndLaunch(output.yaml, launchCommand!), "Copied config.yaml and launch command.")
                }
              >
                Copy config + command
              </button>
              <button type="button" disabled={!result} onClick={copyLink}>
                Copy link
              </button>
              {runMode === "serving" && (
                <button
                  type="button"
                  disabled={!result}
                  aria-expanded={showClient}
                  aria-controls={`client-${catalog.id.replaceAll("/", "-")}`}
                  onClick={() => {
                    setOutputTab("commands");
                    setShowClient(!showClient);
                  }}
                >
                  Show request
                </button>
              )}
              {Object.keys(catalog.env).length > 0 && (
                <button type="button" aria-pressed={showEnv} onClick={() => setShowEnv(!showEnv)}>
                  Show environment
                </button>
              )}
            </div>
            <Tabs.List className="recipe-tabs" aria-label="Output format">
              <Tabs.Trigger value="commands">Commands</Tabs.Trigger>
              <Tabs.Trigger value="yaml">config.yaml</Tabs.Trigger>
            </Tabs.List>
          </div>
          {showEnv && (
            <pre className="recipe-environment" tabIndex={0} aria-label="Environment variables">
              <code>
                {Object.entries(catalog.env)
                  .map(([name, value]) => `${name}=${value}`)
                  .join("\n")}
              </code>
            </pre>
          )}
          {failure && (
            <div role="alert" className="recipe-error">
              <p>{failure}</p>
              <button type="button" onClick={() => setAdvanced(true)}>
                Review settings ↓
              </button>
            </div>
          )}
          <Tabs.Content value="commands" className="recipe-command-content">
            {result && output && (
              <>
                <div className="recipe-code-heading">
                  <span>{runMode === "sdk" ? "Python SDK" : runMode === "inference" ? "Generate" : "Serve"}</span>
                </div>
                <pre
                  tabIndex={0}
                  aria-label={
                    runMode === "sdk" ? "SDK command" : runMode === "inference" ? "Inference command" : "Server command"
                  }
                >
                  <code>{launchCommand}</code>
                </pre>
                <p className="matrix-note">
                  Uses your settings; Copy config + command writes config.yaml first. Run from an installed FastVideo
                  checkout.
                </p>
                {runMode === "serving" && (
                  <details
                    className="recipe-request-code"
                    id={`client-${catalog.id.replaceAll("/", "-")}`}
                    open={showClient}
                    onToggle={(event) => setShowClient(event.currentTarget.open)}
                  >
                    <summary>{result.websocketUrl ? "Health check and WebSocket" : "Example request"}</summary>
                    <button type="button" onClick={() => copy(result.clientCommand, "Copied example request.")}>
                      Copy request command
                    </button>
                    <pre tabIndex={0} aria-label="Client command">
                      <code>{result.clientCommand}</code>
                    </pre>
                    {result.websocketUrl && (
                      <p>
                        WebSocket URL: <code>{result.websocketUrl}</code>
                      </p>
                    )}
                  </details>
                )}
              </>
            )}
          </Tabs.Content>
          <Tabs.Content value="yaml" className="recipe-command-content">
            {output && (
              <pre tabIndex={0} aria-label="Generated YAML">
                <code>{output.yaml}</code>
              </pre>
            )}
          </Tabs.Content>
        </Tabs.Root>
        <p role="status" className="recipe-copy-status">
          {notice}
        </p>
      </section>
      <details className="recipe-install">
        <summary>
          Installation <span>{catalog.runtime.label.replace(/\s*REST/gi, "")}</span>
        </summary>
        {catalog.requirements?.length ? (
          <ul>
            {catalog.requirements.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        ) : null}
        <div className="recipe-guide-links">
          {catalog.runtime.install_url && <a href={guideUrl(catalog.runtime.install_url)}>Installation guide ↗</a>}
          {catalog.guide && <a href={guideUrl(catalog.guide.url)}>Model guide ↗</a>}
          {catalog.runtime.client_guide_url && <a href={guideUrl(catalog.runtime.client_guide_url)}>Client guide ↗</a>}
        </div>
      </details>
      <section className="recipe-matrix" aria-label="Configuration settings">
        <MatrixRow title="Hardware">
          <div className="option-chips hardware-backends" role="group" aria-label="Hardware backend">
            {deployments.map((deployment) => (
              <button
                key={deployment.id}
                type="button"
                aria-pressed={catalog.id === deployment.id}
                onClick={() => {
                  if (catalog.id !== deployment.id) selectRuntime(deployment.id);
                }}
              >
                {deploymentLabel(deployment, deployments)}
              </button>
            ))}
          </div>
          <div className="hardware-resource-grid">
            <HardwarePicker
              backend={mlx ? "mlx" : "cuda"}
              catalog={hardwareCatalog.records}
              status={hardwareCatalog.status}
              error={hardwareCatalog.error}
              reload={hardwareCatalog.reload}
              value={hardware}
              onChange={chooseHardware}
              gpuCount={gpuCount}
            />
            <div className="matrix-resources">
              <span className="matrix-resource-title">Resources</span>
              {fields.filter((field) => field.path === "generator.engine.num_gpus").map(renderField)}
              {mlx && <p>1 Apple Silicon host</p>}
              <a
                href={sitePath(
                  mlx
                    ? "/getting_started/installation/mlx"
                    : hardwareRecord?.name.toLowerCase().includes("dgx spark")
                      ? "/getting_started/installation/spark"
                      : "/getting_started/installation/gpu",
                )}
              >
                Setup guide ↗
              </a>
            </div>
          </div>
          <RecipeFacts
            validity={failure ? "invalid" : result ? "valid" : "loading"}
            memory={memory}
            retryMemory={capacityModel.status === "error" ? capacityModel.retry : undefined}
          />
        </MatrixRow>
        {catalog.workload === "i2v" && runMode !== "serving" && (
          <MatrixRow title="Inputs">
            <div className="matrix-field">
              <label htmlFor={sourceImageId} className="matrix-field-label">
                Source image path
              </label>
              <Input
                id={sourceImageId}
                value={sourceImage}
                required
                aria-invalid={!sourceImage.trim()}
                aria-describedby={`${sourceImageId}-hint`}
                placeholder="/path/to/first-frame.png"
                onChange={(event) => {
                  setSourceImage(event.target.value);
                  setNotice("");
                }}
              />
              <p id={`${sourceImageId}-hint`} className="matrix-note">
                Local path to the first frame. FastVideo reads it on the machine that runs the command.
              </p>
            </div>
          </MatrixRow>
        )}
        {model.family === "MiniMax H3" && (
          <MatrixRow title="Components">
            {model.id === "fasth3-trim" && (
              <div className="option-chips" aria-label="Recipe components">
                {["NVFP4 transformer", "50-layer NVFP4 encoder", "Lightweight video VAE", "H3 audio VAE"].map(
                  (name) => (
                    <span className="option-chip-static" key={name}>
                      {name}
                    </span>
                  ),
                )}
              </div>
            )}
            <p className="matrix-note">
              Transformer weights come from the maintained recipe. Swap the text encoder and video decoder below.
            </p>
          </MatrixRow>
        )}
        {standardGroups.map((group) => (
          <MatrixRow title={groupTitle(group) ?? group} key={group}>
            <div className="matrix-options-grid">{groupFields(group).map(renderField)}</div>
          </MatrixRow>
        ))}
        <details
          className="matrix-advanced"
          open={advanced}
          onToggle={(event) => setAdvanced(event.currentTarget.open)}
        >
          <summary>
            Advanced <span>Server, topology, and runtime settings</span>
          </summary>
          {advancedGroups.map((group) => (
            <MatrixRow title={groupTitle(group) ?? group} key={group}>
              <div className="matrix-options-grid">{groupFields(group).map(renderField)}</div>
              {group.includes("parallelism") && (
                <button
                  className="matrix-auto"
                  type="button"
                  onClick={() => {
                    const next = { ...edits };
                    for (const field of fields.filter((field) => /parallelism\.(tp_size|sp_size)$/.test(field.path)))
                      next[field.path] = -1;
                    setEdits(next);
                    setReset(reset + 1);
                    setParseErrors(
                      Object.fromEntries(Object.entries(parseErrors).filter(([path]) => !path.includes("parallelism"))),
                    );
                    setNotice("Parallelism set to automatic.");
                  }}
                >
                  Use automatic parallelism
                </button>
              )}
            </MatrixRow>
          ))}
        </details>
      </section>
      <div className="recipe-bottom-actions">
        <span>Copy config and launch together, or download config.yaml first.</span>
        <Button
          variant="ghost"
          onClick={() => {
            setEdits({});
            setSourceImage("");
            setParseErrors({});
            setLinkNote("");
            setReset(reset + 1);
            setNotice("Restored the baseline configuration.");
          }}
        >
          Reset changes
        </Button>
      </div>
    </>
  );
}

function MatrixRow({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="matrix-row">
      <h2>{title}</h2>
      <div className="matrix-row-content">{children}</div>
    </div>
  );
}

/** One model's recipe. The catalog is CookbookDirectory. */
export default function Cookbook({ modelId }: { modelId: string }) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  const [index, setIndex] = useState<Index>();
  const [selected, setSelected] = useState("");
  const [catalog, setCatalog] = useState<Catalog>();
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    api
      .loadIndex(indexUrl(), { signal: controller.signal })
      .then((data) => {
        if (!data.models.some((model) => model.deployments.length)) {
          throw new Error("No cookbook deployments are available. Check the catalog and retry.");
        }
        setIndex(data);
        const requested = deploymentFromUrl();
        const deployments = data.models.filter((model) => model.id === modelId).flatMap((model) => model.deployments);
        setSelected(deployments.some((item) => item.id === requested) ? requested! : (deployments[0]?.id ?? ""));
      })
      .catch((error) => {
        if (!controller.signal.aborted) setError(errorText(error));
      });
    return () => controller.abort();
  }, [retry, modelId]);
  useEffect(() => {
    if (!index || !selected || !recipePages.some((page) => page.id === modelId)) return;
    const controller = new AbortController();
    setCatalog(undefined);
    setError("");
    api
      .loadDeployment(index, selected, { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setCatalog(data);
      })
      .catch((error) => {
        if (!controller.signal.aborted) setError(errorText(error));
      });
    return () => controller.abort();
  }, [index, selected, modelId]);
  function select(value: string) {
    setSelected(value);
    setCatalog(undefined);
    setError("");
    const url = new URL(window.location.href);
    clearLink(url);
    url.searchParams.set("deployment", value);
    window.history.pushState(null, "", url);
  }
  useEffect(() => {
    const restore = () => {
      const requested = deploymentFromUrl();
      const available = index?.models.find((item) => item.id === modelId)?.deployments ?? [];
      const next = available.find((deployment) => deployment.id === requested)?.id ?? available[0]?.id;
      if (!next) return;
      // The deployment loader clears and reloads the catalog only when the deployment changes.
      setSelected(next);
    };
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, [index, modelId]);
  const model = index?.models.find((model) => model.id === modelId);
  const directoryModel = modelDirectory.find((model) => model.id === modelId);
  if (directoryModel && !directoryModel.configurable)
    return mounted ? (
      <SourceRecipe model={directoryModel} />
    ) : (
      <div className="cookbook not-prose recipe-detail">
        <ModelHeader model={directoryModel} />
        <p>{directoryModel.description}</p>
        <p className="recipe-loading">Loading recipe…</p>
        <a href={`https://github.com/hao-ai-lab/FastVideo/blob/main/${directoryModel.recipes[0].source}`}>
          View maintained example ↗
        </a>
      </div>
    );
  return (
    <div className="cookbook not-prose recipe-detail">
      {error ? (
        <div role="alert" className="space-y-3 rounded-lg border p-4">
          <p>{error}</p>
          <Button
            variant="outline"
            onClick={() => {
              setCatalog(undefined);
              setIndex(undefined);
              setRetry(retry + 1);
            }}
          >
            Retry loading recipes
          </Button>
        </div>
      ) : catalog?.id === selected ? (
        <Editor key={catalog.id} catalog={catalog} deployments={model?.deployments ?? []} selectRuntime={select} />
      ) : (
        <div className="recipe-loading">
          {directoryModel && <ModelHeader model={directoryModel} />}
          <div className="option-chips" role="group" aria-label="Hardware backend">
            {model?.deployments.map((deployment) => (
              <button
                key={deployment.id}
                type="button"
                aria-pressed={selected === deployment.id}
                onClick={() => select(deployment.id)}
              >
                {deploymentLabel(deployment, model?.deployments ?? [])}
              </button>
            ))}
          </div>
          <p role="status">Loading deployment settings…</p>
        </div>
      )}
    </div>
  );
}

const GPU_COUNT_PATH = "generator.engine.num_gpus";
/** Returns new edits where every fixed parallel size that no longer divides `gpus` becomes automatic. */
function fitParallelism(fields: Field[], edits: Record<string, Value>, gpus: number): Record<string, Value> {
  const stale = fields.filter((field) => {
    if (!/\.parallelism\.[a-z_]+_size$/.test(field.path)) return false;
    const size = edits[field.path] ?? field.value;
    return typeof size === "number" && size > 0 && (size > gpus || gpus % size !== 0);
  });
  return stale.length ? { ...edits, ...Object.fromEntries(stale.map((field) => [field.path, -1])) } : edits;
}

type DeploymentChoice = { runtime: string; label: string };

/** Backend name when it is unique; the deployment's hardware label when several share a backend. */
function deploymentLabel(deployment: DeploymentChoice, deployments: DeploymentChoice[]) {
  const backend = (item: DeploymentChoice) => (item.runtime.includes("mlx") ? "MLX" : "CUDA");
  if (deployments.filter((item) => backend(item) === backend(deployment)).length < 2) return backend(deployment);
  return deployment.label.replace(/\s*REST$/i, "");
}
