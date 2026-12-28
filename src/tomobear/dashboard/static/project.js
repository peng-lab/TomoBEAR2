"use strict";

// The project page: its branches as one graph, what needs a look, and every tilt-series
// against every step. States and messages come with the project's document; the numbers
// (tilts, defocus, picks) arrive after it.

const VERDICT = { ok: "p", warning: "w", unknown: "w", fail: "f", crashed: "f", none: "" };
const VERDICT_WORD = { ok: "PASS", warning: "WARN", unknown: "UNKNOWN", fail: "FAIL", crashed: "CRASHED",
  none: "not run" };
const MARK = { ok: "✓", warning: "!", unknown: "?", fail: "✗", crashed: "✗", none: "–" };
const RANK = { crashed: 4, fail: 3, warning: 2, unknown: 1, ok: 0, none: -1 };
const MANY = 12; // more tilt-series than this, and a step's squares become a bar

const SHORT = {
  "prepare-tilt-series": "motion", "import-tilt-stack": "import", "align-tilt-series": "align",
  "qc-coarse-alignment": "coarse QC", "generate-fiducial-seed": "seed", "track-fiducials": "track",
  "fine-align-tilt-series": "fine", "build-ctf-stack": "CTF stack", "estimate-ctf": "CTF fit",
  "import-tomogram": "import", "build-final-aligned-stack": "final stack", "correct-ctf": "CTF correct",
  "reconstruct-tomogram": "reconstruct", "segment-tomogram": "segment", "prepare-template": "template",
  "import-picks": "import", "pick-particles": "pick", "filter-picks": "filter",
  "visualize-picks": "visualize", "import-particles": "import", "extract-particles": "extract",
};
// Where on a series' page a group of steps is.
const SECTION_OF = { motion: "", alignment: "alignment", ctf: "ctf", tomogram: "tomogram",
  membranes: "membranes", template: "tomogram", picking: "tomogram", particles: "tomogram" };

const branchTitle = (id) => (id === "-" ? "the branch without a label" : id);

function branchRows(branch) {
  if (!branch) return [];
  return branch.nodes.flatMap((id) => {
    const node = doc().nodes.find((one) => one.id === id);
    return node.rows.map((row) => ({ node, row }));
  });
}

const cellOf = (row, series) => row.cells[series] || { s: "none" };

function worst(row) {
  const states = Object.values(row.cells).map((cell) => cell.s);
  const found = states.reduce((best, one) => (RANK[one] > RANK[best] ? one : best), "none");
  return VERDICT[found];
}

function worstOfSeries(rows, series) {
  return VERDICT[rows.map(({ row }) => cellOf(row, series).s)
    .reduce((best, one) => (RANK[one] > RANK[best] ? one : best), "none")];
}

const messagesOf = (cell) => (cell.qc || []).flatMap((one) => one.warnings || []);

function secondsText(seconds) {
  if (seconds == null) return "";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;
  return `${(seconds / 3600).toFixed(1)} h`;
}

function clip(text, most) { return text.length > most ? `${text.slice(0, most - 1)}…` : text; }

function cellTip(series, step, cell, click) {
  const lines = [`${series} · ${step}`, VERDICT_WORD[cell.s] +
    (cell.exit ? `, exit code ${cell.exit}` : "") + (cell.sec != null ? ` · ${secondsText(cell.sec)}` : "")];
  const said = messagesOf(cell);
  if (said.length) lines.push(clip(said[0], 260) + (said.length > 1 ? ` (and ${said.length - 1} more)` : ""));
  if (cell.s === "crashed" && said.length) lines.push("(the message is an earlier run's)");
  if (click) lines.push(click);
  return lines.join("\n");
}

function chip(stateName, text = VERDICT_WORD[stateName]) {
  return el("span", { class: `chip ${VERDICT[stateName] || "n"}` }, text);
}

// ---- the graph -------------------------------------------------------------------------------

const NODE = { width: 268, gap: 34, rise: 26, line: 19, top: 34 };

function squares(node, row, branch) {
  const names = doc().series;
  const section = SECTION_OF[node.group];
  if (names.length <= MANY) {
    return el("span", { class: "squares" }, names.map((series) => {
      const cell = cellOf(row, series);
      return el("a", { class: `sq ${VERDICT[cell.s]}`, href: href(live.place.project, branch, "series", series, section),
        "aria-label": `${series}, ${row.step}: ${VERDICT_WORD[cell.s]}`,
        "data-tip": cellTip(series, row.step, cell, `click: ${series} at this step`) });
    }));
  }
  const groups = [["crashed", "fail"], ["warning", "unknown"], ["none"], ["ok"]];
  const found = groups.map((states) => names.filter((series) => states.includes(cellOf(row, series).s)));
  const words = ["fail", "warn", "none", "pass"];
  const kinds = ["f", "w", "", "p"];
  const said = [found[0].length ? `${found[0].length} ✗` : null, found[1].length ? `${found[1].length} !` : null]
    .filter(Boolean).join(" ");
  return [el("span", { class: "stack" }, found.map((series, at_) => series.length ? el("a", {
    class: `sq ${kinds[at_]}`, style: `flex: ${series.length} 1 4px; width: auto`,
    href: href(live.place.project, branch, "step", row.step, words[at_]),
    "aria-label": `${row.step}: ${words[at_]} in ${series.length} tilt-series`,
    "data-tip": `${row.step}: ${words[at_] === "none" ? "not run" : words[at_].toUpperCase()} in ` +
      `${series.length} of ${names.length}\n${clip(series.join(", "), 200)}\nclick: those tilt-series` }) : null)),
  el("span", { class: "counts" }, said || `${found[3].length} ✓`)];
}

function runNode(run, branch) {
  const names = doc().series;
  const taken = run.series ? new Set(run.series) : null;
  const where = href(live.place.project, run.branch || branch, "mra", run.name);
  const said = `${run.finished} of ${run.planned} iterations` +
    (run.particles ? ` · ${run.particles.toLocaleString()} particles` : "");
  return [
    el("a", { class: "name", href: where, title: run.name }, run.name, " ",
      el("span", {}, run.finished >= run.planned && run.planned ? "finished" : said)),
    el("div", { class: "line" }, el("span", { class: "step" },
      taken ? `${taken.size} of ${names.length} series` : "series not recorded"),
    taken && names.length <= MANY ? el("span", { class: "squares" }, names.map((series) =>
      el("span", { class: `sq ${taken.has(series) ? "di" : "do"}`,
        "data-tip": `${series} ${taken.has(series) ? "is in" : "was left out of"} ${run.name}` }))) : null),
  ];
}

// Each branch a column, each group of steps a row; a node shared by branches stands in the
// first one's column. A run stands under the particles it took, indented under its parent.
function drawGraph() {
  const document_ = doc();
  const here = live.place.branch;
  const columns = document_.branches.filter((one) => one.nodes.length);
  if (!columns.length) return null;
  const about = (node) => {
    const owner = document_.branches.find((one) => one.id === node.branches[0]);
    return [node.branches.length > 1 ? "shared" : null, (owner.about || {})[node.group]].filter(Boolean).join(" · ");
  };
  const height = (node) => NODE.top + node.rows.length * NODE.line + 8;
  const placed = {};
  let y = 40;
  for (const group of [...new Set(document_.nodes.map((node) => node.group))]) {
    const nodes = document_.nodes.filter((node) => node.group === group);
    for (const node of nodes) {
      const column = columns.findIndex((one) => node.branches.includes(one.id));
      placed[node.id] = { node, x: 10 + column * (NODE.width + NODE.gap), y, h: height(node) };
    }
    y += Math.max(...nodes.map(height)) + NODE.rise;
  }
  const runs = [];
  const ends = columns.map(() => y);
  const orphans = [];
  for (const [column, branch] of columns.entries()) {
    const mine = document_.runs.filter((run) => run.branch === branch.id);
    const depthOf = (run, seen = 0) => {
      const parent = mine.find((one) => one.name === run.parent);
      return parent && seen < 4 ? 1 + depthOf(parent, seen + 1) : 0;
    };
    const ordered = [];
    const add = (parent) => mine.filter((run) => (mine.some((one) => one.name === run.parent)
      ? run.parent : null) === parent).forEach((run) => { ordered.push(run); add(run.name); });
    add(null);
    for (const run of ordered) {
      const depth = depthOf(run);
      const x = 10 + column * (NODE.width + NODE.gap) + 22 + depth * 16;
      runs.push({ run, branch: branch.id, column, x, y: ends[column], h: NODE.top + NODE.line + 4,
        w: NODE.width - 22 - depth * 16 });
      ends[column] += NODE.top + NODE.line + 14;
    }
  }
  for (const run of document_.runs) {
    if (!runs.some((one) => one.run === run)) orphans.push(run);
  }
  const bottom = Math.max(y - NODE.rise + 12, ...ends);
  const width = 20 + columns.length * (NODE.width + NODE.gap) - NODE.gap;
  const graph = el("div", { class: "graph", style: `width:${width}px;height:${bottom}px` });

  const at_ = columns.findIndex((one) => one.id === here);
  if (at_ >= 0) {
    const own = Object.values(placed).filter(({ node }) => node.branches[0] === here);
    const top = Math.min(...own.map((one) => one.y)) - 8;
    if (own.length) {
      graph.append(el("div", { class: "lane-box", style: `left:${2 + at_ * (NODE.width + NODE.gap)}px;` +
        `top:${top}px;width:${NODE.width + 16}px;height:${Math.max(ends[at_],
          ...own.map((one) => one.y + one.h)) - top + 8}px` }));
    }
  }
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("width", width);
  svg.setAttribute("height", bottom);
  const line = (path, on) => {
    const one = document.createElementNS(NS, "path");
    one.setAttribute("d", path);
    one.setAttribute("fill", "none");
    one.setAttribute("stroke", on ? "var(--accent)" : "var(--strong)");
    one.setAttribute("stroke-width", on ? "2" : "1.5");
    svg.append(one);
  };
  const chosen = new Set((branchOf() || { nodes: [] }).nodes);
  for (const { from, to } of document_.edges) {
    const a = placed[from];
    const b = placed[to];
    if (!a || !b) continue;
    const [x1, y1, x2, y2] = [a.x + 40, a.y + a.h, b.x + 40, b.y];
    const on = chosen.has(to) && (chosen.has(from) || document_.branches.some((one) => one.id === here
      && one.tomograms_of));
    // To another column the line leaves by the side, so it is not taken for coming from
    // the nodes below this one, and runs down the gap.
    const side = a.x + NODE.width;
    line(x1 === x2 ? `M${x1} ${y1}V${y2}` : `M${side} ${a.y + 16}H${side + NODE.gap / 2 + 4}V${y2 - 13}H${x2}V${y2}`, on);
  }
  for (const [column, branch] of columns.entries()) {
    const mine = runs.filter((one) => one.column === column);
    const last = placed[branch.nodes[branch.nodes.length - 1]];
    if (!mine.length || !last) continue;
    const x = 10 + column * (NODE.width + NODE.gap) + 10;
    line(`M${x} ${last.y + last.h}V${mine[mine.length - 1].y + 18}`, branch.id === here);
    for (const one of mine) line(`M${x} ${one.y + 18}H${one.x}`, branch.id === here);
  }
  graph.append(svg);
  for (const [column, branch] of columns.entries()) {
    graph.append(el("a", { href: href(live.place.project, branch.id), style: "position:absolute;top:4px;" +
      `left:${10 + column * (NODE.width + NODE.gap)}px;width:${NODE.width}px`, class: "mono any",
    title: branch.lane || "" }, el("b", {}, branchTitle(branch.id)), " ",
    el("span", { class: "muted" }, branch.lane ? branch.lane.split("/").pop() : "")));
  }
  for (const { node, x, y: top, h } of Object.values(placed)) {
    const branch = node.branches.includes(here) ? here : node.branches[0];
    const ran = node.rows.some((row) => Object.values(row.cells).some((cell) => cell.s !== "none"));
    graph.append(el("div", { class: `node${chosen.has(node.id) ? "" : " dim"}${ran ? "" : " todo"}`,
      style: `left:${x}px;top:${top}px;width:${NODE.width}px;height:${h}px` },
    el("a", { class: "name", href: href(live.place.project, branch, "step", node.rows[0].step) }, node.title, " ",
      el("span", {}, about(node))),
    node.rows.map((row) => el("div", { class: "line" }, el("a", { class: "step", title: row.step,
      href: href(live.place.project, branch, "step", row.step) }, SHORT[row.step] || row.step),
    squares(node, row, branch)))));
  }
  for (const one of runs) {
    graph.append(el("div", { class: `node run${one.branch === here ? "" : " dim"}${one.run.finished ? "" : " todo"}`,
      style: `left:${one.x}px;top:${one.y}px;width:${one.w}px;height:${one.h}px` }, runNode(one.run, one.branch)));
  }
  return { graph, orphans };
}

// ---- what needs a look -------------------------------------------------------------------------

// Messages that begin alike but for their numbers are one, shown with its first example.
function gathered(row) {
  const found = new Map();
  for (const [series, cell] of Object.entries(row.cells)) {
    if (RANK[cell.s] < 1) continue;
    const said = cell.s === "crashed" ? [`the step ended with exit code ${cell.exit ?? "?"}`] : messagesOf(cell);
    for (const text of said.length ? said : ["no message was recorded"]) {
      const key = `${cell.s}|${text.replace(/[-−+]?\d[\d.,]*/g, "#").slice(0, 70)}`;
      if (!found.has(key)) found.set(key, { state: cell.s, text, series: [] });
      if (!found.get(key).series.includes(series)) found.get(key).series.push(series);
    }
  }
  return [...found.values()].sort((a, b) => RANK[b.state] - RANK[a.state]);
}

function seriesList(names, section) {
  const total = doc().series.length;
  if (names.length === total && total > 1) return el("b", {}, `all ${total}`);
  const shown = names.slice(0, 8);
  return [shown.map((one, index) => [index ? ", " : "", el("a", { href: branchHref("series", one, section) }, one)]),
    names.length > 8 ? ` and ${names.length - 8} more` : ""];
}

function lookItems(rows, all = false) {
  return rows.flatMap(({ node, row }) => gathered(row).map((one) => ({ node, row, ...one })))
    .sort((a, b) => RANK[b.state] - RANK[a.state])
    .map(({ node, row, state: verdict, text, series }) => el("div", { class: "look" },
      el("div", { class: "row" }, chip(verdict),
        all ? null : el("a", { href: branchHref("step", row.step) }, el("b", {}, SHORT[row.step] || row.step)),
        el("span", {}, seriesList(series, SECTION_OF[node.group]))),
      el("span", { class: "any" }, all ? text : clip(text, 320),
        series.length > 1 && /\d/.test(text) ? el("span", { class: "muted" }, ` (as said for ${series[0]})`) : null)));
}

// ---- the table -----------------------------------------------------------------------------------

const fixed = (value, digits, tail = "") => (value == null ? "–" : `${value.toFixed(digits)}${tail}`);
const whole = (value) => (value == null ? "–" : Math.round(value).toLocaleString());

function seriesTable(rows) {
  const document_ = doc();
  const names = document_.series;
  const read = names.map((name) => seriesNumbers(name) || {});
  const best = (one) => (one.picks && one.picks.search_sigma && one.picks.scores.length
    ? one.picks.scores[0] / one.picks.search_sigma : null);
  const sum = (values) => values.filter((one) => one != null).reduce((a, b) => a + b, 0);
  const numbers = [
    ["Tilts used", (one) => (one.tilts_used == null ? "–" : `${one.tilts_used} / ${one.tilts}`), null],
    ["Defocus µm", (one) => fixed(one.defocus_um, 2), null],
    ["Fit at 0° Å", (one) => fixed(one.fit_angstrom, 1), null],
    ["Residual nm", (one) => fixed(one.residual_nm, 2) + (one.residual_is_shift ? "*" : ""), null],
    ["Picks", (one) => whole(one.picks && one.picks.count), () => whole(sum(read.map((one) => one.picks && one.picks.count)))],
    ["Above height", (one) => whole(one.picks && one.picks.above),
      () => whole(sum(read.map((one) => one.picks && one.picks.above)))],
    ["Best σ", (one) => fixed(best(one), 1), null],
  ];
  const cells = (name) => rows.map(({ node, row }) => {
    const cell = cellOf(row, name);
    return el("td", { class: "mark" }, cell.s === "none" ? el("span", { class: "muted",
      "data-tip": cellTip(name, row.step, cell) }, "–") : el("a", { class: `chip ${VERDICT[cell.s]}`,
      href: branchHref("series", name, SECTION_OF[node.group]),
      "aria-label": `${row.step}: ${VERDICT_WORD[cell.s]}`, "data-tip": cellTip(name, row.step, cell) }, MARK[cell.s]));
  });
  return [el("div", { class: "scroll" }, el("table", { class: "t" },
    el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Series"),
      numbers.map(([title]) => el("th", { scope: "col", class: "num" }, title)),
      rows.map(({ row }) => el("th", { scope: "col", class: "mark" },
        el("a", { href: branchHref("step", row.step), title: row.step }, SHORT[row.step] || row.step))))),
    el("tbody", {}, names.map((name, index) => el("tr", { class: "go", onclick: (event) => {
      if (!event.target.closest("a")) location.hash = branchHref("series", name);
    } }, el("th", { scope: "row" }, el("a", { href: branchHref("series", name) }, name)),
    numbers.map(([, said]) => el("td", { class: "num" }, said(read[index]))), cells(name)))),
    el("tfoot", {}, el("tr", {}, el("th", { scope: "row" }, `All ${names.length}`),
      numbers.map(([, , total]) => el("td", { class: "num" }, total ? total() : "")),
      rows.map(({ row }) => {
        const bad = Object.values(row.cells).filter((cell) => RANK[cell.s] >= 3).length;
        const warned = Object.values(row.cells).filter((cell) => cell.s === "warning" || cell.s === "unknown").length;
        return el("td", { class: "mark" }, [bad ? `${bad} ✗` : null, warned ? `${warned} !` : null]
          .filter(Boolean).join(" "));
      }))))),
  read.some((one) => one.residual_is_shift) ? el("p", { class: "small muted" },
    "* no beads: the median shift of the last projection matching, not a residual.") : null];
}

// ---- the page -------------------------------------------------------------------------------------

function pdfItems() {
  const { pdfs } = doc();
  return pdfs.length ? pdfs.map((file) => ({ text: file.split("/").pop(), note: file, tab: true,
    to: `/pdf/${encodeURIComponent(live.place.project)}/${file.split("/").map(encodeURIComponent).join("/")}` }))
    : [{ text: "No PDF report yet: ask the assistant for one", act: () =>
      handToAssistant(`Make the PDF report of the project ${doc().shown}, branch ${branchTitle(live.place.branch)}.`) }];
}

function drawProject() {
  const document_ = doc();
  const branch = branchOf();
  const rows = branchRows(branch);
  const numbers = document_.series.map(seriesNumbers).filter(Boolean);
  const total = (field) => {
    const found = numbers.map((one) => one.picks && one.picks[field]).filter((one) => one != null);
    return found.length ? found.reduce((a, b) => a + b, 0).toLocaleString() : "–";
  };
  const seconds = rows.flatMap(({ row }) => Object.values(row.cells)).map((cell) => cell.sec || 0)
    .reduce((a, b) => a + b, 0);
  const title = branchTitle(branch.id);
  const graph = drawGraph();
  const note = numbersNote();
  const looks = lookItems(rows);
  const tile = (said, value) => el("div", {}, el("span", {}, said), el("b", {}, value));
  fill($("project-view"), ...[
    el("div", { class: "bar end" },
      el("div", {}, el("h1", {}, document_.project), el("p", { class: "muted any" }, document_.shown +
        (document_.branches.length > 1 ? ` · ${document_.branches.length} branches` : "") +
        (branch.input ? ` · ${title} starts from ${branch.input}` : ""))),
      el("div", { class: "row" },
        menuButton(el("button", { type: "button", class: "btn" }, "PDF reports ▾"), pdfItems, true),
        el("a", { class: "btn", href: branchHref("journal") }, "Journal"),
        el("button", { type: "button", class: "btn dark", onclick: newBranch }, "+ New branch…"))),
    el("div", { class: "tiles" },
      tile("Tilt-series", String(document_.series.length)),
      tile(`Picks in ${title}`, total("count")),
      tile("Above the one-false-positive height", total("above")),
      tile(`Run time of ${title}'s steps`, seconds ? secondsText(seconds) : "–")),
    note ? el("p", { class: "muted", role: "status" }, note) : null,
    ...document_.problems.map((text) => el("p", { class: "connection" }, text)),
    el("div", { class: "columns" },
      el("section", { class: document_.branches.length > 1 ? "panel wide" : "panel" },
        el("div", { class: "bar" }, el("h2", { class: "h2" }, "Pipeline, every branch"),
          el("span", { class: "small muted" }, "a step's name opens it for every tilt-series")),
        graph ? [
          el("div", { class: "legend" },
            el("span", {}, document_.series.length <= MANY
              ? `Squares, in order: ${document_.series.join(" ")}` : "Bars: tilt-series by state"),
            [["p", "pass"], ["w", "warn"], ["f", "fail"], ["", "not run"]].map(([kind, text]) =>
              el("span", {}, el("i", { class: `sq ${kind}` }), text)),
            document_.runs.length && document_.series.length <= MANY ? [
              el("span", {}, el("i", { class: "sq di" }), "in an MRA run"),
              el("span", {}, el("i", { class: "sq do" }), "left out of it")] : null),
          el("div", { class: "scroll" }, graph.graph),
          graph.orphans.length ? el("p", { class: "small muted" }, "MRA runs of no lane in this clone: ",
            graph.orphans.map((run, index) => [index ? ", " : "", el("a", { href: branchHref("mra", run.name) }, run.name)]))
            : null,
        ] : el("p", {}, "No lane config in this clone names this project, so its steps cannot be followed. " +
          "Its tilt-series, picks and runs open from the menu above.")),
      el("section", { class: "panel" }, el("h2", { class: "h2" }, `Needs a look · ${title}`),
        looks.length ? looks : el("p", { class: "muted" }, rows.length ? "No step warned, failed or crashed."
          : "Nothing to show without a lane."))),
    el("section", { class: "panel" },
      el("div", { class: "bar" }, el("h2", { class: "h2" }, `Tilt-series and steps · ${title}`),
        el("span", { class: "small muted" }, "a row opens the series, a step's heading opens the step")),
      rows.length ? seriesTable(rows) : el("p", { class: "row" }, document_.series.map((series) =>
        el("a", { href: branchHref("series", series) }, series)))),
    el("section", { class: "panel", id: "jobs", hidden: true }),
  ].filter(Boolean));
  drawJobs();
}

// The branch's Slurm jobs, from show_project's snapshot (status.py).
function drawJobs() {
  const panel = $("jobs");
  if (!panel) return;
  const data = live.lane && live.lane.data;
  panel.hidden = !data || !((data.waiting || []).length + (data.jobs || []).length);
  if (panel.hidden) return;
  const waiting = (data.waiting || []).map((job) => el("li", {}, `${job.id} ${job.name} · queued` +
    (job.reason ? ` (${job.reason})` : "")));
  const logged = [...(data.jobs || [])].reverse().slice(0, 8).map((job) => el("li", {},
    `${[job.id, job.name].filter(Boolean).join(" ") || job.log} · ${job.outcome}` + (job.slurm ? ` · Slurm ${job.slurm.state}` +
      (job.slurm.elapsed ? `, ${job.slurm.elapsed}` : "") : ""),
    (job.failed || []).map((failed) => [" · failed: ", el("a", { href: branchHref("series", failed.series),
      onclick: () => { work.failure = failed; } }, `${failed.series} ${failed.step}`)])));
  fill(panel, el("h2", { class: "h2" },
    `Slurm jobs of ${data.lane} · ${waiting.length} queued, ${(data.jobs || []).length} logged`),
  el("ul", { class: "jobs" }, waiting, logged));
}

// ---- the journal ------------------------------------------------------------------------------------

async function drawJournal() {
  const view = $("journal-view");
  const project = live.place.project;
  if (view.dataset.project !== project) fill(view, el("p", { class: "muted" }, "Reading the journal."));
  view.dataset.project = project;
  let journal;
  try {
    journal = await api(`/api/journal/${encodeURIComponent(project)}`);
  } catch (error) {
    fill(view, el("p", { class: "error" }, error.message));
    return;
  }
  if (live.place.kind !== "journal" || live.place.project !== project) return;
  fill(view,
    el("div", {}, el("h1", {}, `Journal of ${project}`), el("p", { class: "muted" },
      "Every dry run and submission of submit_lanes.py, by a person or the assistant, newest first.")),
    el("section", { class: "panel" }, journal.rows.length ? el("div", { class: "scroll" }, el("table", { class: "t" },
      el("thead", {}, el("tr", {}, ["When", "What", "Who", "Config", "Tilt-series", "Stages and jobs", "Reason"]
        .map((title) => el("th", { scope: "col" }, title)))),
      el("tbody", {}, journal.rows.map((row) => el("tr", {},
        el("td", {}, localTime(row.at)),
        el("td", {}, row.event === "dry-run" ? el("span", { class: "chip n" }, "dry run")
          : el("span", { class: `chip ${row.outcome === "submitted" ? "p" : row.outcome ? "f" : "n"}` },
            row.outcome || "submit")),
        el("td", {}, (row.user || "–") + (row.assistant ? ", with the assistant" : "")),
        el("td", { class: "mono any" }, (row.config || "–").split("/").pop()),
        el("td", {}, row.series.length > 4 ? `${row.series.length} series` : row.series.join(", ")),
        el("td", {}, row.stages.map((stage) => el("div", {}, el("b", {}, stage.name),
          ` ${stage.from || (stage.steps || []).join(", ")}` + (stage.until && stage.until !== stage.from ? ` → ${stage.until}` : "") +
          (row.jobs[stage.name] ? ` · job ${row.jobs[stage.name]}` : "")))),
        el("td", { class: "any" }, row.reason || el("span", { class: "muted" }, "–"),
          row.problems.map((text) => el("div", { class: "error" }, text)))))))) 
      : el("p", {}, "Nothing was submitted through submit_lanes.py for this project, or before it kept a journal.")));
}
