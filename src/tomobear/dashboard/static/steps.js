"use strict";

// The pages of a step over every tilt-series, of one tilt-series with every step, and of
// an MRA run. The tomogram's viewer is app.js's, the CTF's charts ctf.js's, the classes
// mra.js's; what is here stands around them.

const SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"];

// ---- charts -----------------------------------------------------------------------------------

function svg(tag, properties = {}, ...children) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(properties)) {
    if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else if (value != null) element.setAttribute(name, value);
  }
  element.append(...children.flat(Infinity).filter((one) => one != null));
  return element;
}

// One line a tilt-series, on one axis. Up to five have a colour each; more are drawn alike
// in grey, and the one under the pointer stands out with its name: more hues than that
// cannot be told apart.
// lines: [{ name, points: [[x, y]], colour }]; level: { value, text }.
function linesChart({ lines, xLabel, yLabel, logX = false, level = null, label, onpick, dots = false }) {
  const width = 640;
  const height = 290;
  const [left, right, top, bottom] = [52, 632, 14, 240];
  const all = lines.flatMap((one) => one.points);
  if (!all.length) return el("p", { class: "muted" }, "Nothing to draw yet.");
  const fx = (value) => (logX ? Math.log10(value) : value);
  let [x0, x1] = [Math.min(...all.map((one) => fx(one[0]))), Math.max(...all.map((one) => fx(one[0])))];
  const ys = all.map((one) => one[1]).concat(level ? [level.value] : []);
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (x1 - x0 < 1e-9) { x0 -= 0.5; x1 += 0.5; }
  if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
  const pad = (y1 - y0) * 0.06;
  y0 -= pad;
  y1 += pad;
  const x = (value) => left + ((fx(value) - x0) / (x1 - x0)) * (right - left);
  const y = (value) => bottom - ((value - y0) / (y1 - y0)) * (bottom - top);
  const text = (at_, said, extra = {}) => svg("text", { x: at_[0], y: at_[1], fill: "var(--muted)",
    "font-size": 11, ...extra }, said);
  const step = niceStep((y1 - y0) / 5);
  const digits = step < 0.01 ? 3 : step < 0.1 ? 2 : step < 1 ? 1 : 0;
  const parts = [];
  for (let value = Math.ceil(y0 / step) * step; value <= y1; value += step) {
    parts.push(svg("line", { x1: left, x2: right, y1: y(value), y2: y(value), stroke: "var(--line)" }),
      text([left - 8, y(value) + 4], value.toFixed(digits), { "text-anchor": "end" }));
  }
  const ticks = [];
  if (logX) for (let power = Math.ceil(x0); power <= x1; power += 1) ticks.push(10 ** power);
  else {
    const xStep = niceStep((x1 - x0) / 6);
    for (let value = Math.ceil(x0 / xStep) * xStep; value <= x1; value += xStep) ticks.push(value);
  }
  parts.push(...ticks.map((value) => text([x(value), bottom + 16], logX ? value.toLocaleString() : `${Math.round(value)}`,
    { "text-anchor": "middle" })));
  parts.push(text([(left + right) / 2, bottom + 36], xLabel, { "text-anchor": "middle" }),
    text([12, (top + bottom) / 2], yLabel, { "text-anchor": "middle",
      transform: `rotate(-90 12 ${(top + bottom) / 2})` }));
  const many = lines.length > SERIES_COLOURS.length;
  for (const one of lines) {
    if (!one.points.length) continue;
    const colour = one.colour || "var(--strong)";
    const path = one.points.map((point) => `${x(point[0]).toFixed(1)},${y(point[1]).toFixed(1)}`).join(" ");
    const shown = svg("polyline", { points: path, fill: "none", stroke: colour, "stroke-width": many ? 1.2 : 2,
      "stroke-linejoin": "round", opacity: many ? 0.6 : 1 });
    const marks = dots && !many ? one.points.map((point) => svg("circle", { cx: x(point[0]), cy: y(point[1]), r: 2.5,
      fill: colour })) : [];
    const group = svg("g", { "data-tip": one.tip || one.name, style: onpick ? "cursor:pointer" : null,
      onclick: () => onpick && onpick(one.name),
      onmouseenter: () => { shown.setAttribute("stroke-width", 3); shown.setAttribute("opacity", 1);
        if (many) shown.setAttribute("stroke", "var(--accent)"); },
      onmouseleave: () => { shown.setAttribute("stroke-width", many ? 1.2 : 2);
        shown.setAttribute("opacity", many ? 0.6 : 1); shown.setAttribute("stroke", colour); } },
    svg("polyline", { points: path, fill: "none", stroke: "transparent", "stroke-width": 12 }), shown, marks);
    parts.push(group);
  }
  if (level) {
    parts.push(svg("line", { x1: left, x2: right, y1: y(level.value), y2: y(level.value), stroke: "var(--ink)",
      "stroke-width": 1.5, "stroke-dasharray": "5 4", "pointer-events": "none" }),
    text([left + 8, y(level.value) - 6], level.text, { fill: "var(--ink)", stroke: "var(--panel)", "stroke-width": 4, "paint-order": "stroke" }));
  }
  return svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label, class: "chart",
    "font-family": "system-ui, sans-serif" }, parts);
}

const colourOf = (name) => {
  const names = doc().series;
  return names.length <= SERIES_COLOURS.length ? SERIES_COLOURS[names.indexOf(name)] : null;
};

function chartKey() {
  const names = doc().series;
  if (names.length > SERIES_COLOURS.length) {
    return el("p", { class: "small muted" }, "One line a tilt-series: point at one for its name.");
  }
  return el("div", {}, names.map((name) => el("span", { class: "key" }, el("i", { style:
    `display:inline-block;width:18px;height:3px;border-radius:2px;background:${colourOf(name)}` }), name)));
}

// ---- a step over every tilt-series ----------------------------------------------------------------

// What the person set on the page, kept while it redraws; per branch.
const picking = { branch: null, mode: "own", cut: null, ticked: new Set() };

function stepChips(rows, current, link) {
  const parts = [];
  let shared = null;
  for (const { node, row } of rows) {
    const label = node.label || "shared";
    if (label !== shared) parts.push(el("li", { class: "grp" }, label === "shared" ? "shared" : label));
    shared = label;
    parts.push(el("li", {}, link(node, row, row.step === current ? " cur" : "")));
  }
  return parts;
}

function tomlValue(value) {
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(tomlValue).join(", ")}]`;
  if (value && typeof value === "object") {
    return `{ ${Object.entries(value).map(([key, one]) => `${key} = ${tomlValue(one)}`).join(", ")} }`;
  }
  return String(value);
}

const tomlText = (sections) => sections.map(([name, values]) => [`[${name}]`,
  ...Object.entries(values).map(([key, value]) => `${key} = ${tomlValue(value)}`)].join("\n")).join("\n\n");

function copyButton(text) {
  const button = el("button", { type: "button", class: "btn", onclick: async () => {
    try {
      await navigator.clipboard.writeText(text());
      button.textContent = "Copied";
      setTimeout(() => { button.textContent = "Copy"; }, 1500);
    } catch { button.textContent = "Select and copy"; }
  } }, "Copy");
  return button;
}

const FILTERS = { fail: ["fail", "crashed"], warn: ["warning", "unknown"], pass: ["ok"], none: ["none"] };

function drawStep() {
  const view = $("step-view");
  const branch = branchOf();
  const rows = branchRows(branch);
  const found = rows.find(({ row }) => row.step === live.place.target);
  if (!found) {
    fill(view, el("h1", {}, live.place.target || "Steps"), el("p", {}, branch.lane
      ? `${branch.lane} has no step of this name.` : "This branch has no lane config in this clone, so its steps cannot be followed."));
    return;
  }
  const { node, row } = found;
  const document_ = doc();
  const filter = FILTERS[live.place.section] ? live.place.section : null;
  const names = document_.series.filter((name) => !filter || FILTERS[filter].includes(cellOf(row, name).s));
  const counts = {};
  for (const name of document_.series) {
    const kind = VERDICT_WORD[cellOf(row, name).s];
    counts[kind] = (counts[kind] || 0) + 1;
  }
  const step = row.step;
  const chain = el("ol", { class: "steps", "aria-label": "Steps of this branch, coloured by their worst state" },
    stepChips(rows, step, (_, one, cur) => {
      const bad = Object.values(one.cells).filter((cell) => RANK[cell.s] >= 3).length;
      const warned = Object.values(one.cells).filter((cell) => cell.s === "warning" || cell.s === "unknown").length;
      return el("a", { class: `sc ${worst(one) || "n"}${cur}`, href: branchHref("step", one.step),
        "aria-current": cur ? "page" : null }, one.step + (bad ? ` · ${bad} ✗` : warned ? ` · ${warned} !` : ""));
    }),
    document_.runs.filter((run) => run.branch === branch.id).length ? el("li", {}, el("a", { class: "sc n",
      href: branchHref("mra", document_.runs.filter((run) => run.branch === branch.id).pop().name) },
    `mra · ${counted(document_.runs.filter((run) => run.branch === branch.id).length, "run")}`)) : null);
  const head = el("div", { class: "bar end" },
    el("div", {}, el("h1", {}, `${node.title} `, el("span", { class: "muted", style: "font-weight:400" },
      `in ${branchTitle(branch.id)}, ${filter ? `${names.length} of ${document_.series.length}` : `all ${names.length}`} tilt-series`)),
    el("p", { class: "muted" }, el("span", { class: "mono" }, step), node.branches.length > 1
      ? ` · shared by ${node.branches.map(branchTitle).join(" and ")}` : "",
    " · ", Object.entries(counts).map(([word, count]) => `${word} ${count}`).join(", "),
    filter ? [" · ", el("a", { href: branchHref("step", step) }, "show every tilt-series")] : null)),
    names.length ? el("a", { class: "btn", href: branchHref("series", names[0], SECTION_OF[node.group]) },
      "Series one by one ▸") : null);
  const note = numbersNote();
  const settings = branch.settings[node.group];
  const failure = el("div", { class: "failure", id: "step-failure" });
  fill(view, ...[
    chain, head, note ? el("p", { class: "muted", role: "status" }, note) : null,
    node.group === "picking" ? pickingPanels(names)
      : node.group === "alignment" ? perTiltPanel(names, "alignment", "measure_nm",
        "Fit error on each tilt", "nm", "The mean residual of the fine alignment on each tilt, or, without beads, the last shift.")
        : node.group === "ctf" ? el("div", { class: "columns" },
          perTiltPanel(names, "ctf", "defocus_um", "Defocus on each tilt", "µm", ""),
          perTiltPanel(names, "ctf", "fit_angstrom", "How far the CTF fit reached", "Å",
            "Lower is better. Tilts without Thon rings have no value and are left out here."))
          : null,
    failure,
    stepTable(node, row, names),
    el("div", { class: "columns" },
      el("section", { class: "panel" },
        el("div", { class: "bar" }, el("h2", { class: "h2" }, `This step's settings in ${branchTitle(branch.id)}`),
          el("span", { class: "mono muted any" }, branch.lane || "")),
        settings ? el("pre", { class: "toml" }, tomlText(settings))
          : el("p", { class: "muted" }, "The lane sets nothing for it: the pipeline's defaults."),
        el("div", { class: "row" }, el("button", { type: "button", class: "btn", onclick: () => handToAssistant(
          `In ${branch.lane} (project ${document_.shown}, branch ${branchTitle(branch.id)}) I want to change the settings of ` +
          `${step}. Show me the dry run before anything is submitted. The change: `) }, "Change it… (dry run)"),
        el("button", { type: "button", class: "btn", onclick: () => handToAssistant(
          `I want a new branch of ${document_.shown} that starts from ${step} of ${branch.lane}. What should differ: `) },
        "New branch from this step…"))),
      el("section", { class: "panel" }, el("h2", { class: "h2" }, "QC on this step"),
        gathered(row).length ? lookItems([{ node, row }], true)
          : el("p", { class: "muted" }, "Nothing warned or failed."))),
  ].filter(Boolean));
}

function perTiltPanel(names, part, field, title, unit, caption) {
  const lines = names.map((name) => {
    const data = (seriesNumbers(name) || {})[part];
    const values = data && data[field];
    return { name, colour: colourOf(name), points: values ? data.tilt_deg.map((angle, index) => [angle, values[index]])
      .filter((one) => one[1] != null).sort((a, b) => a[0] - b[0]) : [] };
  }).filter((one) => one.points.length);
  return el("section", { class: "panel" }, el("div", { class: "bar" }, el("h2", { class: "h2" }, title),
    el("span", { class: "small muted" }, "click a line to open its series")),
  lines.length ? [chartKey(), linesChart({ lines, xLabel: "tilt angle, degrees", yLabel: unit, dots: true,
    label: `${title}, one line per tilt-series`, onpick: (name) => {
      location.hash = branchHref("series", name, part);
    } })] : el("p", { class: "muted" }, numbersNote() || "No values recorded for this step."),
  caption ? el("p", { class: "small muted" }, caption) : null);
}

// ---- picking: one axis, one threshold ---------------------------------------------------------------

const withScores = (names) => names.map((name) => ({ name, picks: (seriesNumbers(name) || {}).picks }))
  .filter((one) => one.picks && one.picks.scores.length);

// Ranks to draw: every one of the first ten, then evenly on the log scale.
function thinned(count) {
  const found = new Set([count]);
  for (let power = 0; power <= Math.log10(count); power += 0.02) found.add(Math.round(10 ** power));
  return [...found].filter((one) => one <= count).sort((a, b) => a - b);
}

function pickingPanels(names) {
  const read = withScores(names);
  if (!read.length) {
    return el("section", { class: "panel" }, el("h2", { class: "h2" }, "Scores by tomogram, on one axis"),
      el("p", { class: "muted" }, numbersNote() || "No picks with scores in this branch yet."));
  }
  const key = `${live.place.project}/${live.place.branch}`;
  if (picking.branch !== key) Object.assign(picking, { branch: key, mode: "own", cut: null, ticked: new Set() });
  const heights = read.map((one) => one.picks.floor_sigma).filter((one) => one != null);
  const canOwn = heights.length === read.length;
  if (!canOwn) picking.mode = "one";
  const low = Math.min(...read.map((one) => one.picks.scores[one.picks.scores.length - 1]));
  const high = Math.max(...read.map((one) => one.picks.scores[0]));
  if (picking.cut == null) {
    picking.cut = canOwn ? Math.min(high, Math.max(...read.map((one) => one.picks.floor_sigma * one.picks.search_sigma)))
      : low;
  }
  const span = (values, digits) => {
    const [a, b] = [Math.min(...values).toFixed(digits), Math.max(...values).toFixed(digits)];
    return a === b ? a : `${a}–${b}`;
  };
  const kept = (one) => (picking.mode === "own" ? one.picks.above
    : one.picks.scores.filter((score) => score >= picking.cut).length);
  const chart = el("div");
  const body = el("tbody");
  const foot = el("tfoot");
  const pre = el("pre", { class: "toml" });
  const sigmas = el("p", { class: "small muted" });
  const range = el("input", { type: "range", min: "0", max: "1000", "aria-label": "One score for every series",
    style: "width:100%" });
  range.value = String(Math.round(((picking.cut - low) / (high - low || 1)) * 1000));
  const total = () => read.map(kept).reduce((a, b) => a + b, 0);
  const toml = () => (picking.mode === "own" ? "[pick]\nnumber_of_false_positives = 1.0"
    : `[pick]\ncut_off = ${picking.cut.toFixed(4)}`) +
    `  # ${total().toLocaleString()} picks in ${counted(read.length, "tilt-series", "tilt-series")}`;
  const update = () => {
    const own = picking.mode === "own";
    range.disabled = own;
    fill(chart, linesChart({ logX: true, xLabel: "rank of the pick, log scale",
      yLabel: own ? "score (σ)" : "score", label: "Score against rank, one line per tomogram",
      lines: read.map((one) => ({ name: one.name, colour: colourOf(one.name),
        tip: `${one.name}: ${one.picks.count.toLocaleString()} picks\nclick to open it`,
        points: thinned(one.picks.scores.length).map((rank) => [rank,
          one.picks.scores[rank - 1] / (own ? one.picks.search_sigma : 1)]) })),
      level: own ? { value: Math.max(...heights), text: `one-false-positive height, ${span(heights, 2)}σ` }
        : { value: picking.cut, text: `score ${picking.cut.toFixed(4)}` },
      onpick: (name) => { location.hash = branchHref("series", name, "tomogram"); } }));
    fill(body, ...read.map((one) => el("tr", {}, el("th", { scope: "row" },
      colourOf(one.name) ? el("span", { class: "dot", style: `background:${colourOf(one.name)}` }) : null, one.name),
    el("td", { class: "num" }, kept(one).toLocaleString()),
    el("td", { class: "num muted" }, one.picks.count.toLocaleString()))));
    fill(foot, el("tr", {}, el("th", { scope: "row" }, `All ${read.length}`),
      el("td", { class: "num" }, total().toLocaleString()),
      el("td", { class: "num" }, read.map((one) => one.picks.count).reduce((a, b) => a + b, 0).toLocaleString())));
    pre.textContent = toml();
    sigmas.textContent = own ? "" : canOwn
      ? `${picking.cut.toFixed(4)} is ${span(read.map((one) => picking.cut / one.picks.search_sigma), 1)}σ of each ` +
        "search's own noise: one score is not the same height in every tomogram." : "";
  };
  const radio = (mode, text) => {
    const input = el("input", { type: "radio", name: "threshold-mode", checked: picking.mode === mode,
      disabled: mode === "own" && !canOwn, onchange: () => { picking.mode = mode; update(); } });
    return el("label", { class: "opt" }, input, el("span", {}, text));
  };
  range.addEventListener("input", () => {
    picking.cut = low + (Number(range.value) / 1000) * (high - low);
    update();
  });
  update();
  return el("div", { class: "columns" },
    el("section", { class: "panel wide" },
      el("div", { class: "bar" }, el("h2", { class: "h2" }, "Scores by tomogram, on one axis"),
        el("span", { class: "small muted" }, "point at a line for its series, click to open it")),
      chartKey(), chart,
      el("p", { class: "small muted" }, "Each line is one tomogram's picks from best to worst. Only the picks the " +
        "search kept are here, so no threshold below its own can be tried without running it again.")),
    el("section", { class: "panel" }, el("h2", { class: "h2" }, "Threshold for the branch"),
      radio("own", ["Each series at its own one-false-positive height",
        canOwn ? el("span", { class: "muted" }, ` (${span(heights, 2)}σ)`) : " (these picks carry no noise estimate)"]),
      radio("one", "One score for every series"), range, sigmas,
      el("div", { style: "max-height:300px;overflow-y:auto" }, el("table", { class: "t" },
        el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Series"),
          el("th", { scope: "col", class: "num" }, "Kept"), el("th", { scope: "col", class: "num" }, "Of"))), body, foot)),
      pre,
      el("div", { class: "row" }, copyButton(() => pre.textContent), el("button", { type: "button", class: "btn dark",
        onclick: () => handToAssistant(`In ${branchOf().lane || "the lane"} (project ${doc().shown}, branch ` +
          `${branchTitle(live.place.branch)}) set this threshold and run pick-particles and what follows it again. ` +
          `Show me the dry run first.\n\n${toml()}`) }, "Hand to the assistant")),
      el("p", { class: "small muted" }, "[pick] is one per branch, so its threshold is chosen here, with every " +
        "series in view. The page changes nothing: the line goes into the lane, or the assistant runs the step again after its dry run.")));
}

// ---- the table of a step --------------------------------------------------------------------------------

const COLUMNS = {
  alignment: [["Tilts used", (one) => (one.tilts_used == null ? "–" : `${one.tilts_used} / ${one.tilts}`)],
    ["Method", (one) => (one.alignment ? one.alignment.method : "–")],
    ["Tracked", (one) => whole(one.alignment && one.alignment.tracked)],
    ["Tilt axis", (one) => fixed(one.alignment && one.alignment.axis_deg, 1, "°")],
    ["Residual nm", (one) => fixed(one.residual_nm, 2)]],
  ctf: [["Defocus µm", (one) => fixed(one.defocus_um, 2)], ["Fit at 0° Å", (one) => fixed(one.fit_angstrom, 1)],
    ["Without rings", (one) => whole(one.ctf && one.ctf.without_rings)]],
  tomogram: [["Size, voxels", (one) => (one.tomogram ? [...one.tomogram.shape_zyx].reverse().join(" × ") : "–")],
    ["Voxel Å", (one) => fixed(one.tomogram && one.tomogram.voxel_angstrom, 2)],
    ["Depth nm", (one) => fixed(one.tomogram && one.tomogram.depth_nm, 0)]],
  membranes: [["Membranes, % of the volume", (one) => fixed(one.membrane_percent, 1)]],
  picking: [["Depth nm", (one) => fixed(one.tomogram && one.tomogram.depth_nm, 0)],
    ["Picks", (one) => whole(one.picks && one.picks.count)], ["Above height", (one) => whole(one.picks && one.picks.above)],
    ["Height σ", (one) => fixed(one.picks && one.picks.floor_sigma, 2)],
    ["Best σ", (one) => fixed(sigmaAt(one, 0), 2)], ["Lowest σ", (one) => fixed(sigmaAt(one, -1), 2)],
    ["Beyond noise", (one) => (one.picks && one.picks.beyond_noise != null
      ? `${one.picks.beyond_noise > 0 ? "+" : ""}${whole(one.picks.beyond_noise)}` : "–")],
    ["Spread in z (even) nm", (one) => (one.picks && one.picks.z_sd_nm != null
      ? `${one.picks.z_sd_nm.toFixed(0)} (${fixed(one.picks.even_nm, 0)})` : "–")]],
};
COLUMNS.particles = COLUMNS.picking.slice(0, 3);

function sigmaAt(one, index) {
  if (!one.picks || !one.picks.search_sigma || !one.picks.scores.length) return null;
  return one.picks.scores.at(index) / one.picks.search_sigma;
}

function stepTable(node, row, names) {
  const columns = COLUMNS[node.group] || [];
  const pickable = node.group === "picking" || node.group === "particles";
  const line = el("div", { class: "row" });
  const say = () => {
    const ticked = names.filter((name) => picking.ticked.has(name));
    fill(line, el("span", {}, el("b", {}, `${ticked.length} ticked`),
      ticked.length ? ` · ${clip(ticked.join(", "), 90)}` : ""),
    el("button", { type: "button", class: "btn dark", disabled: !ticked.length, onclick: () => {
      const left = doc().series.filter((name) => !picking.ticked.has(name));
      handToAssistant(`Set up a new MRA run of ${doc().shown}, branch ${branchTitle(live.place.branch)} ` +
        `(${branchOf().lane}), with the particles of these tilt-series only: ${ticked.join(", ")}.` +
        (left.length ? ` Left out: ${left.join(", ")}.` : "") + " Work on a copy of the config, show me the dry run, " +
        "and submit only when I say so. The reason for this choice: ");
    } }, "New MRA run from the ticked series…"),
    el("span", { class: "small muted" }, "goes to the assistant: a config copy, a dry run, then a submission with a reason"));
  };
  if (pickable) say();
  return el("section", { class: "panel" },
    el("div", { class: "bar" }, el("h2", { class: "h2" }, "Per tilt-series"),
      el("span", { class: "small muted" }, "a row opens that series at this step")),
    el("div", { class: "scroll" }, el("table", { class: "t" },
      el("thead", {}, el("tr", {}, pickable ? el("th", { scope: "col" }, "MRA") : null, el("th", { scope: "col" }, "Series"),
        columns.map(([title]) => el("th", { scope: "col", class: "num" }, title)),
        el("th", { scope: "col", class: "num" }, "Time"), el("th", { scope: "col" }, "State"),
        el("th", { scope: "col" }, "Message"))),
      el("tbody", {}, names.map((name) => {
        const cell = cellOf(row, name);
        const one = seriesNumbers(name) || {};
        const said = messagesOf(cell);
        return el("tr", { class: "go", onclick: (event) => {
          if (!event.target.closest("a, input, button")) location.hash = branchHref("series", name, SECTION_OF[node.group]);
        } },
        pickable ? el("td", {}, el("input", { type: "checkbox", checked: picking.ticked.has(name),
          "aria-label": `Take ${name} into the next MRA run`, onchange: (event) => {
            if (event.target.checked) picking.ticked.add(name); else picking.ticked.delete(name);
            say();
          } })) : null,
        el("th", { scope: "row" }, el("a", { href: branchHref("series", name, SECTION_OF[node.group]) }, name)),
        columns.map(([, value]) => el("td", { class: "num" }, value(one))),
        el("td", { class: "num" }, secondsText(cell.sec) || "–"),
        el("td", {}, cell.s === "crashed" ? el("button", { type: "button", class: "chip f", onclick: () =>
          showFailure(name, row.step, $("step-failure")) }, "CRASHED: its logs") : chip(cell.s)),
        el("td", { class: "small any" }, said.length ? clip(said[0], 150) + (said.length > 1
          ? ` (+${said.length - 1})` : "") : ""));
      })))),
    pickable ? line : null);
}

// ---- one tilt-series --------------------------------------------------------------------------------------

function drawSeriesPage(keep) {
  const { target, section } = live.place;
  const same = keep && work.series === `${live.base}/${target}`;
  work.series = `${live.base}/${target}`;
  if (!same) {
    $("series-failure").replaceChildren();
    $("part-pages").replaceChildren();
    $("part-pages").dataset.of = "";
  }
  drawSeriesFacts();
  loadSeries(target, same);
  loadCtf(target, same);
  $("threshold-link").href = branchHref("step", "pick-particles");
  if (work.failure && work.failure.series === target) {
    showFailure(target, work.failure.step, $("series-failure"));
    work.failure = null;
  }
  if (section) goToSection(section);
}

function goToSection(name) {
  const part = $(`part-${name}`) || document.querySelector(`#part-pages [data-page="${name}"]`);
  if (!part) return;
  if (part.tagName === "DETAILS") part.open = true;
  requestAnimationFrame(() => part.scrollIntoView({ behavior: "auto", block: "start" }));
}

const PAGES = { "tilt-alignment": "Alignment as the PDF draws it", "aligned-tilts": "Aligned tilts",
  membranes: "Membranes", "pick-scores": "Pick scores", "correlation-map": "Correlation map",
  gallery: "Gallery by score", "gallery-2": "Gallery, page 2" };

// All of a series' page that is not a viewer: from the project's document and the numbers.
function drawSeriesFacts() {
  const name = live.place.target;
  const branch = branchOf();
  const rows = branchRows(branch);
  const one = seriesNumbers(name) || {};
  const cells = rows.map(({ node, row }) => ({ node, step: row.step, cell: cellOf(row, name) }));
  fill($("series-steps"), ...stepChips(rows, null, (node, row) => {
    const cell = cellOf(row, name);
    const kind = `sc ${VERDICT[cell.s] || "n"}`;
    const tip = cellTip(name, row.step, cell, cell.s === "crashed" ? "click: its logs" : null);
    return cell.s === "crashed" ? el("button", { type: "button", class: kind, "data-tip": tip,
      onclick: () => showFailure(name, row.step, $("series-failure")) }, row.step)
      : el("a", { class: kind, "data-tip": tip, href: branchHref("series", name, SECTION_OF[node.group]),
        onclick: () => goToSection(SECTION_OF[node.group]) }, row.step);
  }));
  const seconds = cells.reduce((sum, { cell }) => sum + (cell.sec || 0), 0);
  const known = doc().series.includes(name) || cells.some(({ cell }) => cell.s !== "none");
  const facts = [
    one.tilts_used != null ? `${one.tilts_used} of ${one.tilts} tilts` + (one.tilt_range
      ? `, ${one.tilt_range[0].toFixed(0)} to ${one.tilt_range[1] >= 0 ? "+" : ""}${one.tilt_range[1].toFixed(0)}°` : "") : null,
    one.defocus_um != null ? `defocus ${one.defocus_um.toFixed(2)} µm` : null,
    one.residual_nm != null ? `${one.residual_is_shift ? "last shift" : "residual"} ${one.residual_nm.toFixed(2)} nm` : null,
    one.tomogram ? `${[...one.tomogram.shape_zyx].reverse().join(" × ")} voxels at ${one.tomogram.voxel_angstrom.toFixed(2)} Å, ` +
      `${one.tomogram.depth_nm.toFixed(0)} nm deep` : null,
    one.picks ? `${whole(one.picks.count)} picks` + (one.picks.above != null
      ? `, ${whole(one.picks.above)} above the one-false-positive height` : "") : null,
    seconds ? `${secondsText(seconds)} of steps` : null,
  ].filter(Boolean);
  const note = seriesNumbers(name) ? null : numbersNote();
  fill($("series-head"), el("h1", {}, name, " ", el("span", { class: "muted", style: "font-weight:400" },
    `in ${branchTitle(branch.id)}`)), el("p", { class: "muted" }, !known ? `${doc().project} has no tilt-series ${name}.`
    : facts.join(" · ") || note || ""), (one.problems || []).length ? el("ul", { class: "problems" },
    one.problems.map((text) => el("li", {}, text))) : null);

  // Alignment
  const fit = one.alignment;
  $("part-alignment").hidden = !fit;
  if (fit) {
    const points = fit.measure_nm ? fit.tilt_deg.map((angle, index) => [angle, fit.measure_nm[index]])
      .filter((pair) => pair[1] != null).sort((a, b) => a[0] - b[0]) : [];
    const facts_ = [["Method", fit.method], ["Tracked", fit.tracked != null ? `${fit.tracked} points` : null],
      ["Tilt axis", fit.axis_deg != null ? `${fit.axis_deg.toFixed(1)}°` : null],
      ["Tilts left out", String(fit.left_out)],
      [one.residual_is_shift ? "Last shift" : "Mean residual", one.residual_nm != null ? `${one.residual_nm.toFixed(2)} nm` : null]];
    fill($("part-alignment"), el("h2", {}, "Tilt alignment"), el("div", { class: "row" },
      cells.filter(({ node }) => node.group === "alignment").map(({ step, cell }) => el("span", {
        class: `chip ${VERDICT[cell.s] || "n"}`, "data-tip": cellTip(name, step, cell) }, `${SHORT[step]} ${MARK[cell.s]}`))),
    el("div", { class: "columns" }, el("div", { class: "wide" }, points.length ? linesChart({
      lines: [{ name, points, colour: SERIES_COLOURS[0] }], xLabel: "tilt angle, degrees", dots: true,
      yLabel: `${fit.measure || "residual"} (nm)`, label: `${fit.measure || "residual"} on each tilt of ${name}` })
      : el("p", { class: "muted" }, "No per-tilt numbers were recorded.")),
    el("dl", { class: "facts" }, facts_.filter((pair) => pair[1]).flatMap(([term, value]) =>
      [el("dt", {}, term), el("dd", {}, value)]))));
  }

  // The runs that took this series, and those that left it out
  const runs = doc().runs.filter((run) => run.series);
  $("part-runs").hidden = !runs.length;
  fill($("part-runs"), el("h2", {}, "In MRA runs"), el("div", { class: "scroll" }, el("table", { class: "t" },
    el("thead", {}, el("tr", {}, ["Run", "Branch", name, "Tilt-series it took", "Reason given"].map((title) =>
      el("th", { scope: "col" }, title)))),
    el("tbody", {}, runs.map((run) => {
      const taken = run.series.includes(name);
      return el("tr", { class: taken ? "" : "out" }, el("th", { scope: "row" }, el("a", {
        href: href(live.place.project, run.branch || live.place.branch, "mra", run.name) }, run.name)),
      el("td", {}, run.label || "–"), el("td", {}, taken ? "in" : "left out"),
      el("td", {}, `${run.series.length} of ${doc().series.length}`),
      el("td", { class: "any" }, clip(run.reason || "–", 200)));
    })))));

  // The rest of the PDF's pages, drawn when opened
  const pages = (one.pages || []).filter((page) => PAGES[page]);
  if (one.key && $("part-pages").dataset.of !== `${name}/${one.key}`) {
    const open = new Set([...$("part-pages").querySelectorAll("details[open]")].map((part) => part.dataset.page));
    $("part-pages").dataset.of = `${name}/${one.key}`;
    fill($("part-pages"), ...pages.map((page) => {
      const holder = el("div");
      const details = el("details", { class: "panel", "data-page": page, ontoggle: () => {
        if (!details.open || holder.childElementCount) return;
        const said = el("p", { class: "muted" }, "Drawing the page, some seconds the first time…");
        holder.append(said, el("img", { class: "pdf-page", alt: `${PAGES[page]} of ${name}`,
          onload: () => said.remove(), onerror: () => { said.textContent = "This page could not be drawn."; },
          src: at(`/page/${encodeURIComponent(name)}/${one.key}/${page}.png`) }));
      } }, el("summary", {}, PAGES[page]), holder);
      return details;
    }));
    for (const page of open) goToSectionQuietly(page);
    if (pages.includes(live.place.section)) goToSection(live.place.section);
  }

  // Warnings
  const said = cells.filter(({ cell }) => RANK[cell.s] >= 1);
  $("part-warnings").hidden = !said.length;
  fill($("part-warnings"), el("h2", {}, `Warnings · ${said.reduce((sum, { cell }) =>
    sum + Math.max(1, messagesOf(cell).length), 0)}`), ...said.map(({ step, cell }) => el("div", { class: "look" },
    el("div", { class: "row" }, chip(cell.s), el("b", {}, step)),
    messagesOf(cell).map((text) => el("span", { class: "any" }, text)))));

  drawRail(cells, pages, runs, said.length);
}

function goToSectionQuietly(page) {
  const part = document.querySelector(`#part-pages [data-page="${page}"]`);
  if (part) part.open = true;
}

function drawRail(cells, pages, runs, warned) {
  const name = live.place.target;
  const of = (group) => cells.filter(({ node }) => node.group === group);
  const state_ = (found) => VERDICT[found.map(({ cell }) => cell.s)
    .reduce((best, one) => (RANK[one] > RANK[best] ? one : best), "none")];
  const time = (found) => secondsText(found.reduce((sum, { cell }) => sum + (cell.sec || 0), 0) || null);
  const item = (section, title, found = [], extra = "") => el("a", { href: branchHref("series", name, section),
    onclick: () => goToSection(section) }, el("i", { class: `sq ${found.length ? state_(found) : ""}`,
    style: found.length ? null : "visibility:hidden" }), title, el("span", {}, extra || time(found)));
  fill($("series-rail"), ...[
    (seriesNumbers(name) || {}).alignment ? item("alignment", "Tilt alignment", of("alignment")) : null,
    item("ctf", "CTF", of("ctf")), item("tomogram", "Tomogram and picks", [...of("tomogram"), ...of("picking")]),
    runs.length ? item("runs", "In MRA runs", [], String(runs.filter((run) => run.series.includes(name)).length)) : null,
    ...pages.map((page) => item(page, PAGES[page],
      page === "membranes" ? of("membranes") : [])),
    warned ? item("warnings", "Warnings") : null].filter(Boolean));
}

// ---- an MRA run ----------------------------------------------------------------------------------------------

async function drawRunPage(keep) {
  const name = live.place.target;
  const run = doc().runs.find((one) => one.name === name);
  loadRun(name, keep);
  if (!keep || !mra.members || mra.members.run.name !== name) {
    mra.members = null;
    fill($("mra-members"), el("h2", { class: "h2" }, "Particles, by tilt-series"),
      el("p", { class: "muted" }, "Counting the run's particles…"));
    $("mra-setup").replaceChildren();
    $("mra-table").replaceChildren();
    $("mra-lineage").hidden = true;
  }
  drawRunHead(run, name);
  if (!run) return;
  const base = live.base;
  let members;
  try {
    members = await api(`/api/members/${[live.place.project, live.place.branch, name].map(encodeURIComponent).join("/")}`);
  } catch (error) {
    if (live.base === base && live.place.target === name) {
      fill($("mra-members"), el("h2", { class: "h2" }, "Particles, by tilt-series"),
        el("p", { class: "error" }, error.message));
    }
    return;
  }
  if (live.base !== base || live.place.kind !== "mra" || live.place.target !== name) return;
  mra.members = members;
  drawMembers(members);
  drawIterations();
  drawLineage(run, members);
}

function drawRunHead(run, name) {
  if (!run) {
    fill($("mra-head"), el("h1", {}, name));
    return;
  }
  const finished = run.planned && run.finished >= run.planned;
  const names = doc().series;
  fill($("mra-head"), el("div", { class: "bar end" }, el("div", {},
    el("h1", {}, run.name), el("p", { class: "row muted" },
      el("span", { class: `chip ${finished ? "p" : "n"}` }, `${finished ? "finished · " : ""}${run.finished} of ${run.planned} iterations`),
      run.series && names.length <= MANY ? el("span", { class: "squares" }, names.map((one) => el("span", {
        class: `sq ${run.series.includes(one) ? "di" : "do"}`, "data-tip": `${one}: ${run.series.includes(one) ? "in" : "left out"}` }))) : null,
      `${run.particles ? `${run.particles.toLocaleString()} particles` : "particles"}` + (run.series
        ? ` from ${run.series.length} of ${names.length} tilt-series` : "") + (run.label ? ` of ${run.label}` : ""))),
  el("div", { class: "row" },
    run.report ? el("a", { class: "btn", target: "_blank", href: `/pdf/${encodeURIComponent(live.place.project)}/mra/` +
      `${encodeURIComponent(run.name)}_classification_report.pdf` }, "Classification report · PDF") : null,
    el("button", { type: "button", class: "btn dark", onclick: () => handToAssistant(
      `Set up a new MRA run that starts from ${doc().shown}/mra/${run.name}` + (run.config ? ` (its config: ${run.config})` : "") +
      ". Show me the dry run first. What should differ: ") }, "New run from this…"))));
}

function drawMembers(members) {
  const rows = members.rows;
  const out = rows.filter((one) => !one.taken);
  const total = rows.reduce((sum, one) => sum + (one.particles || 0), 0);
  fill($("mra-members"), ...[el("h2", { class: "h2" }, "Particles, by tilt-series"),
    el("div", { style: "max-height:420px;overflow:auto" }, el("table", { class: "t" },
      el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Series"), el("th", { scope: "col" }, "In this run"),
        el("th", { scope: "col", class: "num" }, "Particles"), el("th", { scope: "col", class: "num" }, "Extracted"),
        el("th", { scope: "col", class: "num" }, "Tilts, solved"))),
      el("tbody", {}, rows.map((one) => {
        const range = (seriesNumbers(one.series) || {}).tilt_range;
        return el("tr", { class: one.taken ? "" : "out" }, el("th", { scope: "row" },
          el("a", { href: branchHref("series", one.series) }, one.series)), el("td", {}, one.taken ? "in" : "left out"),
        el("td", { class: "num" }, one.particles != null ? one.particles.toLocaleString() : one.taken ? "?" : "–"),
        el("td", { class: "num" }, one.pool != null ? one.pool.toLocaleString() : "–"),
        el("td", { class: "num" }, range ? `${range[0].toFixed(0)} to ${range[1] >= 0 ? "+" : ""}${range[1].toFixed(0)}°` : "–"));
      })),
      el("tfoot", {}, el("tr", {}, el("th", { scope: "row" }, `All ${rows.length}`),
        el("td", {}, `${rows.length - out.length} of ${rows.length}`), el("td", { class: "num" }, total ? total.toLocaleString() : ""),
        el("td", {}), el("td", {}))))),
    members.problem ? el("p", { class: "error" }, `The run's particle table could not be read: ${members.problem}`) : null,
    el("p", { class: "small muted" }, "Extracted: what the branch holds now for that tilt-series, whether or not this run took it."),
    members.reason ? el("blockquote", {}, el("p", {}, members.reason), el("p", { class: "small muted" },
      `the reason given when it was submitted, ${localTime(members.submitted)}` + (members.by ? `, by ${members.by}` : "")))
      : el("p", { class: "small muted" }, "No reason is on record: it was not submitted through submit_lanes.py, or without one."),
  ].filter(Boolean));
  const setup = members.setup || {};
  fill($("mra-setup"), ...[
    members.references.length ? el("p", {}, `References: ${members.references.join(" · ")}`) : null,
    setup.mask ? el("p", {}, `Mask: ${setup.mask}`) : null,
    members.config ? el("p", { class: "any" }, "Config: ", el("span", { class: "mono" }, members.config)) : null,
  ].filter(Boolean));
}

// The iterations as a table; the row on view is the slider's. Called again by mra.js when it moves.
function drawIterations() {
  const run = mra.run;
  const searches = mra.members ? mra.members.searches : [];
  if (!run || !live.place || live.place.target !== run.name) return;
  const degrees = (value) => (value == null ? "–" : `${Number(value.toFixed(1))}°`);
  const cone = (one) => (one ? `${degrees(one.cone_aperture)} by ${degrees(one.cone_sampling)}` : "–");
  const count = Math.max(run.planned || 0, run.finished, searches.length);
  const resolution = (one) => (one && one.low && run.pixel_angstrom
    ? `${(run.box_px * run.pixel_angstrom / one.low).toFixed(1)} Å` : "–");
  const rows = Array.from({ length: count }, (_, index) => {
    const number = index + 1;
    const found = run.iterations.find((one) => one.number === number);
    const search = searches.find((one) => one.iteration === number);
    const minutes = found && found.started && found.finished
      ? (Date.parse(found.finished) - Date.parse(found.started)) / 60000 : null;
    return el("tr", { class: `${found ? "go" : "out"}${found && run.iterations[mra.iteration] === found ? " now" : ""}`,
      onclick: () => {
        if (!found) return;
        mra.iteration = run.iterations.indexOf(found);
        $("mra-iteration").value = String(mra.iteration);
        renderIteration();
      } }, el("th", { scope: "row" }, String(number)), el("td", { class: "num" }, resolution(search)),
    el("td", { class: "num" }, cone(search)), run.channels.map((channel) => {
      const size = (run.sizes[channel] || [])[index];
      return el("td", { class: "num" }, size != null ? size.toLocaleString() : "–");
    }), el("td", { class: "num" }, minutes != null ? minutesText(minutes) : found ? "–" : "to come"));
  });
  fill($("mra-table"), el("table", { class: "t" }, el("thead", {}, el("tr", {},
    el("th", { scope: "col" }, "It."), el("th", { scope: "col", class: "num" }, "Low-pass"),
    el("th", { scope: "col", class: "num" }, "Cone"), run.channels.map((channel) => el("th", { scope: "col", class: "num" },
      el("span", { class: "dot", style: `background:${channelColour(channel)}` }), `Class ${channel}`)),
    el("th", { scope: "col", class: "num" }, "Time"))), el("tbody", {}, rows)));
}

function drawLineage(run, members) {
  const parts = [];
  const chain = [];
  for (let one = run; one && chain.length < 10; one = doc().runs.find((other) => other.name === one.parent)) {
    chain.unshift(one);
    if (one.parent && !doc().runs.some((other) => other.name === one.parent)) {
      chain.unshift({ name: one.parent, gone: true });
      break;
    }
  }
  const children = doc().runs.filter((one) => one.parent === run.name);
  if (chain.length > 1 || children.length) {
    const link = (one) => (one.gone ? `${one.name} (not in this project)` : one === run ? el("b", {}, one.name)
      : el("a", { href: href(live.place.project, one.branch || live.place.branch, "mra", one.name) }, one.name));
    parts.push(el("h2", { class: "h2" }, "Where its particles come from"), el("p", {}, chain.map((one, index) =>
      [index ? ` → ${one.selection ? `${one.selection} → ` : ""}` : "", link(one)]),
    children.length ? [". Taken further by ", children.map((one, index) => [index ? ", " : "", link(one)])] : null));
  }
  const diff = members.config_diff && members.config_diff.diff;
  if (diff) {
    parts.push(el("details", {}, el("summary", {}, `Its config against ${members.config_diff.from}`),
      el("pre", { class: "toml" }, diff)));
  }
  $("mra-lineage").hidden = !parts.length;
  fill($("mra-lineage"), ...parts);
}
