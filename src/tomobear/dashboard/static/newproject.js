"use strict";

// The start page, and a new project from a data folder: what is in it (show_folder.py),
// its raw tilts (show_tilts.py), then a first branch the assistant drafts. Nothing here
// writes to the data or to a project.

function drawStart() {
  const view = $("start-view");
  if (view.childElementCount) return; // what the person typed stays
  const { workspace } = work;
  const data = el("input", { class: "input mono", id: "data-path", placeholder: "/path/to/the/data/on/the/cluster" });
  const folder = el("input", { class: "input mono", id: "open-path", placeholder: "/path/to/a/project/folder" });
  const said = el("p", { class: "error", role: "alert" });
  const look = () => {
    if (!data.value.trim()) { data.focus(); return; }
    fresh.folder = data.value.trim();
    location.hash = "#new";
    lookAtData();
  };
  const open = async () => {
    said.textContent = "";
    if (!folder.value.trim()) { folder.focus(); return; }
    try {
      const { name } = await api("/api/open", { path: folder.value });
      work.workspace = await api("/api/workspace");
      location.hash = href(name);
    } catch (error) { said.textContent = error.message; }
  };
  const enter = (act) => (event) => { if (event.key === "Enter") act(); };
  data.addEventListener("keydown", enter(look));
  folder.addEventListener("keydown", enter(open));
  fill(view,
    el("div", {}, el("h1", {}, "No project open"), el("p", { class: "muted" }, "A project is one data folder and everything " +
      "run on it: its branches (lane configs), its tilt-series and its MRA runs. Open one, or start from the data.")),
    el("section", { class: "panel" }, el("h2", { class: "h2" }, "Projects in this clone"),
      el("p", { class: "small muted any" }, workspace.outputs), workspace.projects.length ? el("div", { class: "scroll" },
        el("table", { class: "t" }, el("thead", {}, el("tr", {}, ["Project", "Tilt-series", "Branches", "MRA runs"]
          .map((title, index) => el("th", { scope: "col", class: index % 2 ? "num" : "" }, title)))),
        el("tbody", {}, workspace.projects.map((one) => el("tr", { class: "go", onclick: () => { location.hash = href(one.name); } },
          el("th", { scope: "row" }, el("a", { href: href(one.name) }, one.name)), el("td", { class: "num" }, String(one.series)),
          el("td", {}, one.branches.map(branchTitle).join(", ") || "–"), el("td", { class: "num" }, String(one.runs))))))) 
        : el("p", {}, "None yet.")),
    el("section", { class: "panel" }, el("label", { for: "data-path" }, el("h2", { class: "h2" }, "New project: the data on the cluster")),
      data, el("div", { class: "row" }, el("button", { type: "button", class: "btn dark", onclick: look }, "Look at the data"),
        el("span", { class: "small muted" }, "Looking only reads the folder. Nothing is written to it."))),
    el("section", { class: "panel" }, el("label", { for: "open-path" }, el("h2", { class: "h2" }, "Open a project folder by its path")),
      folder, el("div", { class: "row" }, el("button", { type: "button", class: "btn", onclick: open }, "Open"),
        el("span", { class: "small muted" }, "any folder with a registry (artifacts.json), a colleague's too where you may read it")), said));
}

// ---- a new project -----------------------------------------------------------------------------

const fresh = { folder: "", pattern: "", mdocs: "", look: null, tilts: null, wantTilts: false, form: {} };

// Ask the server for one of the two scripts until it has run.
async function askScript(what, extra = {}) {
  const asked = `${fresh.folder}|${fresh.pattern}|${fresh.mdocs}`;
  const body = { folder: fresh.folder, pattern: fresh.pattern, mdocs: fresh.mdocs, ...extra };
  fresh[what] = { running: true, since: Date.now() };
  drawNew();
  for (;;) {
    let answer;
    try {
      answer = await api(what === "look" ? "/api/look" : "/api/tilts", body);
    } catch (error) {
      answer = { error: error.message, data: null, running: false };
    }
    if (asked !== `${fresh.folder}|${fresh.pattern}|${fresh.mdocs}`) return;
    delete body.again;
    fresh[what] = { ...answer, since: fresh[what].since };
    if (!answer.running) break;
    drawNewProgress(what);
    await new Promise((resolve) => setTimeout(resolve, 2000));
  }
  drawNew();
}

function lookAtData(again = false) {
  fresh.tilts = null;
  askScript("look", again ? { again: true } : {});
}

function drawNewProgress(what) {
  const line = $(`new-${what}-progress`);
  if (line) line.textContent = `${what === "look" ? "Reading the folder" : "Reading the raw tilts, a minute or so a tilt-series"}` +
    `… ${Math.round((Date.now() - fresh[what].since) / 1000)} s`;
}

const valueText = (value) => (value == null ? "–" : typeof value === "string" ? value
  : Array.isArray(value) ? value.map(valueText).join(", ") : typeof value === "object"
    ? Object.entries(value).filter(([, one]) => one != null).map(([key, one]) => `${key.replace(/_/g, " ")} ${valueText(one)}`).join(", ")
    : String(value));

function numbered(number, title, said, done, ...children) {
  return el("section", { class: "panel" }, el("div", { class: "row" }, el("b", { class: `chip ${done ? "p" : "n"}` }, done ? "✓" : String(number)),
    el("h2", {}, title), el("span", { class: "small muted" }, said)), children);
}

function drawNew() {
  const view = $("new-view");
  const typing = view.contains(document.activeElement) ? document.activeElement.id : "";
  const looked = fresh.look && fresh.look.data;
  const previewed = fresh.tilts && fresh.tilts.data;
  const field = (id, label, key, holder, hint) => [el("label", { for: id }, label), el("input", { class: "input mono", id,
    value: holder[key] || "", placeholder: hint || "", oninput: (event) => { holder[key] = event.target.value; } })];
  fill(view,
    el("div", {}, el("h1", {}, "New project"), el("p", { class: "muted" },
      "Look at the data, see its raw tilts, let the assistant draft the first branch, then its dry run.")),
    numbered(1, "Data", "read only; nothing is written to it", Boolean(looked && !looked.refusal),
      el("div", { class: "form" }, field("new-folder", "Data folder", "folder", fresh, "/path/on/the/cluster"),
        field("new-pattern", "Name pattern, if asked for", "pattern", fresh), field("new-mdocs", "mdoc folder, if elsewhere", "mdocs", fresh)),
      el("div", { class: "row" }, el("button", { type: "button", class: "btn dark", disabled: Boolean(fresh.look && fresh.look.running),
        onclick: () => { if (fresh.folder.trim()) lookAtData(Boolean(fresh.look)); } }, looked ? "Look again" : "Look at the data"),
      el("span", { class: "muted", id: "new-look-progress", role: "status" }, fresh.look && fresh.look.running ? "Reading the folder…" : "")),
      fresh.look && fresh.look.error ? el("p", { class: "error any" }, fresh.look.error) : null,
      looked ? lookFacts(looked) : null),
    numbered(2, "Raw tilts", "gold beads and the tilt axis, before any branch · show_tilts.py", Boolean(previewed && previewed.series.length),
      el("div", { class: "row" }, el("button", { type: "button", class: "btn", disabled: !looked || Boolean(fresh.tilts && fresh.tilts.running),
        onclick: () => askScript("tilts", fresh.tilts ? { again: true } : {}) }, previewed ? "Read them again" : "Read the raw tilts"),
      previewed && previewed.series.length ? el("a", { class: "btn", target: "_blank", href: `/preview/${fresh.tilts.preview}/tilts.pdf` },
        "All raw-tilt pages · PDF") : null,
      el("span", { class: "muted", id: "new-tilts-progress", role: "status" }, fresh.tilts && fresh.tilts.running ? "Reading the raw tilts…" : "")),
      fresh.tilts && fresh.tilts.error ? el("p", { class: "error any" }, fresh.tilts.error) : null,
      previewed ? tiltsTable(previewed) : null),
    firstBranch(looked, previewed),
    numbered(4, "Dry run and submit", "after the config is written", false,
      el("p", {}, "The assistant shows the dry run in the chat: the stages, the Slurm options and the time limits. It submits " +
        "only when you say so there. The new project then appears in the menu above, with its journal.")));
  if (typing && $(typing)) $(typing).focus(); // an answer that comes in while the form is filled
}

function lookFacts(looked) {
  const rows = Array.isArray(looked.series) ? looked.series : [];
  const signed = (value) => `${value > 0 ? "+" : ""}${value.toFixed(0)}`;
  const range = (values) => [...new Set(values || [])].join(" to ");
  // One warning said of several series is one line.
  const warned = new Map();
  for (const text of (looked.warnings || []).map(valueText)) {
    const [, name, rest] = /^([^\s:]+): (.*)$/s.exec(text) || [null, "", text];
    warned.set(rest, [...(warned.get(rest) || []), name].filter(Boolean));
  }
  const facts = [["Read as", looked.input], ["Files", looked.names && `${looked.names.count}, such as ${(looked.names.sample || [])[0]}`],
    ["mdocs", looked.mdocs], ["Tilt angles from", looked.angles_from], ["Gain", looked.gain]]
    .concat(Object.entries(looked).filter(([key, value]) => key.endsWith("_candidates") && value && value.length)
      .map(([key, value]) => [`${key.replace("_candidates", "")}, choose one`, value]));
  return el("div", { class: "sections" },
    looked.refusal ? el("p", { class: "error any" }, valueText(looked.refusal)) : null,
    el("dl", { class: "facts" }, facts.filter(([, value]) => value != null && valueText(value) !== "")
      .flatMap(([title, value]) => [el("dt", {}, title), el("dd", { class: "any" }, clip(valueText(value), 300))])),
    rows.length ? el("div", { class: "scroll" }, el("table", { class: "t" }, el("thead", {}, el("tr", {},
      ["Series", "Tilts", "Angles", "Subframes a tilt", "Pixel Å", "Tilt axis in the mdoc", "Read"].map((title, index) =>
        el("th", { scope: "col", class: index && index < 6 ? "num" : "" }, title)))),
    el("tbody", {}, rows.map((one) => el("tr", {}, el("th", { scope: "row" }, one.series),
      el("td", { class: "num" }, valueText(one.tilts)),
      el("td", { class: "num" }, one.angle_min != null ? `${signed(one.angle_min)} to ${signed(one.angle_max)}°` : "–"),
      el("td", { class: "num" }, range(one.frames) || "–"),
      el("td", { class: "num" }, typeof one.pixel === "number" ? one.pixel.toFixed(3) : "–"),
      el("td", { class: "num" }, one.mdoc && one.mdoc.RotationAngle ? `${range(one.mdoc.RotationAngle)}°` : "–"),
      el("td", { class: "any" }, one.refusal ? el("span", { class: "error" }, valueText(one.refusal)) : one.verdict || "–")))))) : null,
    [...warned].map(([text, names]) => el("p", { class: "row any" }, el("span", { class: "chip w" }, "WARN"),
      el("span", {}, `${text}${names.length ? ` (${clip(names.join(", "), 120)})` : ""}`))),
    looked.next ? el("p", { class: "small muted any" }, valueText(looked.next)) : null,
    looked.fragment ? el("details", {}, el("summary", {}, "The [data] section this gives"), el("pre", { class: "toml" }, looked.fragment)) : null);
}

function tiltsTable(previewed) {
  return [el("div", { class: "scroll" }, el("table", { class: "t" }, el("thead", {}, el("tr", {},
    ["Tilt nearest 0°", "Series", "Tilts", "Angles", "Bead-like spots", "Typical size", "Tilt axis"].map((title) =>
      el("th", { scope: "col" }, title)))),
  el("tbody", {}, previewed.series.map((one) => el("tr", {},
    el("td", {}, el("img", { class: "thumb", src: `/preview/${fresh.tilts.preview}/${one.picture}`,
      alt: `${one.series}, the tilt nearest 0°` })), el("th", { scope: "row" }, one.series), el("td", {}, String(one.tilts)),
    el("td", {}, `${one.angles[0].toFixed(0)} to ${one.angles[1] >= 0 ? "+" : ""}${one.angles[1].toFixed(0)}°`),
    el("td", {}, String(one.beads)), el("td", {}, one.bead_nm != null ? `${one.bead_nm.toFixed(0)} nm` : "–"),
    el("td", { class: "any" }, one.axis_line, one.recorded_deg != null ? el("div", { class: "small muted" },
      `the metadata says ${one.recorded_deg.toFixed(1)}°`) : null, one.notes.map((text) =>
      el("div", { class: "small muted" }, text)))))))),
  previewed.failures.map((text) => el("p", { class: "error any" }, text)),
  el("p", { class: "small muted" }, "A few spots of one size on every tilt are gold beads; none, and patch tracking is the route. " +
    "Without an mdoc the axis has no sign: check the hand on the first tomogram.")];
}

function firstBranch(looked, previewed) {
  const form = fresh.form;
  // What the folder holds, until the person says otherwise.
  if (!form.chose) form.input = looked && looked.input === "stack" ? "assembled stacks" : "movies, motion-corrected here (MotionCor3)";
  form.alignment = form.alignment || "gold beads (IMOD)";
  form.membranes = form.membranes || "segment with MemBrain-seg, pick inside the membrane mask";
  form.bin = form.bin || "8";
  const radios = (key, title, options) => el("fieldset", {}, el("legend", {}, title), options.map((text) =>
    el("label", { class: "opt" }, el("input", { type: "radio", name: `new-${key}`, checked: form[key] === text,
      onchange: () => { form[key] = text; form.chose = form.chose || key === "input"; } }), el("span", {}, text))));
  const input = (id, label, key, hint) => [el("label", { for: id }, label), el("input", { class: "input", id, value: form[key] || "",
    placeholder: hint, oninput: (event) => { form[key] = event.target.value; } })];
  const draft = () => {
    const axis = previewed && previewed.series.map((one) => one.axis_deg).filter((one) => one != null);
    handToAssistant([`Draft the first lane config of a new project from the data in ${fresh.folder}.`,
      form.name ? `Project: outputs/${form.name}.` : "Suggest a project name.",
      `Input: ${form.input}. Alignment: ${form.alignment}. Membranes: ${form.membranes}. Tomograms at bin ${form.bin}.`,
      form.template ? `Template: ${form.template}.` : "Ask me which template to use.",
      form.diameter ? `Particle diameter: ${form.diameter} Å.` : "",
      fresh.pattern ? `The file names follow the pattern ${fresh.pattern}.` : "",
      axis && axis.length ? `show_tilts.py measured the tilt axis near ${axis[0].toFixed(1)}° (its sign is unknown without an mdoc).` : "",
      "Read the folder yourself, tell me what is still open, then show me the dry run. Submit nothing before I say so."]
      .filter(Boolean).join("\n"));
  };
  return numbered(3, "First branch", "a branch is one lane config; later ones start from any step of this one", false,
    el("div", { class: "form" }, input("new-name", "Project name", "name", "for example ryr1"),
      radios("input", "Input", ["movies, motion-corrected here (MotionCor3)", "assembled stacks"]),
      radios("alignment", "Alignment", ["gold beads (IMOD)", "patch tracking, no gold"]),
      radios("membranes", "Membranes", ["segment with MemBrain-seg, pick inside the membrane mask", "no membranes: search the whole tomogram"]),
      el("label", { for: "new-bin" }, "Tomogram"), el("select", { class: "input", id: "new-bin", onchange: (event) => { form.bin = event.target.value; } },
        ["8", "4"].map((one) => el("option", { value: one, selected: form.bin === one }, `bin${one}`))),
      input("new-template", "Template", "template", "an EMDB entry, such as EMD-2638, or a map's path"),
      input("new-diameter", "Particle diameter, Å", "diameter", "")),
    el("div", { class: "row" }, el("button", { type: "button", class: "btn dark", disabled: !looked, onclick: draft },
      "Draft the config with the assistant"), looked ? null : el("span", { class: "small muted" }, "after the data has been looked at"),
    el("span", { class: "small muted" }, "This writes the question into the chat; you read it and send it.")));
}
