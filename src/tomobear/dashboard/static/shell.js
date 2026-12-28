"use strict";

// The addresses, the menus on top and the polling. An address names a project, one of
// its branches and what of it is on view:
//
//   #                                 the list of projects
//   #new                              a new project from a data folder
//   #hiv5                             a project, at the branch it was last seen at
//   #hiv5/bin8                        its page, bin8 brought forward
//   #hiv5/bin8/step/pick-particles    a step over every tilt-series (/fail: those alone)
//   #hiv5/bin8/series/TS_01/ctf       a tilt-series, at one of its sections
//   #hiv5/bin8/mra/<run>, fsc/<name>  an MRA run, an FSC
//   #hiv5/bin8/journal                the dry runs and submissions
//
// The addresses of the page before the workspace (#series/TS_01, #ctf/..., #mra/...,
// #fsc/...) go to the project the server was started for.

const work = { workspace: null, docs: {}, numbers: {}, asking: null, timer: null };
const KINDS = ["step", "series", "mra", "fsc", "journal"];
const VIEWS = ["start", "new", "project", "journal", "step", "series", "mra", "fsc"];

function href(...parts) {
  return `#${parts.filter((one) => one != null && one !== "").map(encodeURIComponent).join("/")}`;
}

const branchHref = (...rest) => href(live.place.project, live.place.branch, ...rest);

function parseAddress(text) {
  const parts = text.replace(/^#/, "").split("/").filter(Boolean).map((one) => {
    try { return decodeURIComponent(one); } catch { return one; }
  });
  if (!parts.length) {
    const home = work.workspace.home;
    return home ? { project: home[0], branch: home[1], kind: "" } : { kind: "start" };
  }
  if (parts[0] === "new") return { kind: "new" };
  if (parts[0] === "projects") return { kind: "start" };
  const names = work.workspace.projects.map((one) => one.name);
  if (["series", "ctf", "mra", "fsc"].includes(parts[0]) && !names.includes(parts[0])
      && work.workspace.home) {
    const [kind, target] = parts;
    return { project: work.workspace.home[0], branch: work.workspace.home[1],
      kind: kind === "ctf" ? "series" : kind, target, section: kind === "ctf" ? "ctf" : undefined };
  }
  const [project, branch, kind, target, section] = parts;
  return { project, branch, kind: KINDS.includes(kind) ? kind : "", target, section };
}

const doc = () => live.place && work.docs[live.place.project];
const branchOf = (document_ = doc()) =>
  document_ && document_.branches.find((one) => one.id === live.place.branch);
const numbersOf = () => work.numbers[`${live.place.project}/${live.place.branch}`] || null;
const seriesNumbers = (name) => ((numbersOf() || {}).series || {})[name] || null;

// ---- going to an address -----------------------------------------------------------------

async function loadProject(name, fresh = false) {
  if (!work.docs[name] || fresh) {
    work.docs[name] = await api(`/api/project/${encodeURIComponent(name)}`);
  }
  return work.docs[name];
}

function chooseBranch(document_, wanted) {
  const ids = document_.branches.map((one) => one.id);
  if (ids.includes(wanted)) return wanted;
  const last = localStorage.getItem(`tomobear-branch-${document_.project}`);
  if (ids.includes(last)) return last;
  const home = work.workspace.home;
  if (home && home[0] === document_.project && ids.includes(home[1])) return home[1];
  return (document_.branches.find((one) => one.followed) || document_.branches[0]).id;
}

async function go() {
  hideTooltip();
  closeMenus();
  const place = parseAddress(location.hash);
  const ticket = {};
  work.asking = ticket;
  if (place.project && !work.docs[place.project]) setStatus(`Reading ${place.project}.`);
  if (place.project) {
    try {
      const document_ = await loadProject(place.project);
      if (work.asking !== ticket) return; // another address since
      const branch = chooseBranch(document_, place.branch);
      if (place.branch && branch !== place.branch) {
        showConnection(`${place.project} has no branch ${place.branch}; this is ${branch}.`, 8000);
      }
      place.branch = branch;
      localStorage.setItem(`tomobear-branch-${place.project}`, branch);
    } catch (error) {
      if (work.asking !== ticket) return;
      setStatus(error.message, true);
      show({ kind: "start" });
      return;
    }
  }
  setStatus("");
  show(place);
}

function show(place) {
  const before = live.place;
  const base = place.project
    ? `/p/${encodeURIComponent(place.project)}/${encodeURIComponent(place.branch)}` : "";
  if (base !== live.base) {
    live.revision = undefined;
    live.mraRevision = undefined;
    live.lane = null;
  }
  live.base = base;
  live.place = place;
  live.address = place.project
    ? [place.project, place.branch, place.kind, place.target, place.section].filter(Boolean).join("/")
    : place.kind === "new" ? "new" : "";
  const samePage = before && ["project", "branch", "kind", "target"]
    .every((key) => before[key] === place[key]);
  draw_(samePage);
  showAbout();
  if (place.project) followNumbers();
  if (!samePage) {
    window.scrollTo(0, 0);
    pollSoon();
  }
}

// keep: the same page again, after new results or for another of its sections.
function draw_(keep = false) {
  const { kind, target, project } = live.place;
  const view = project ? kind || "project" : kind;
  for (const one of VIEWS) $(`${one}-view`).hidden = one !== view;
  if (!keep) parkViewer3d();
  document.title = [target, project && live.place.branch !== "-" ? live.place.branch : null,
    project || "tomobear"].filter(Boolean).join(" · ");
  drawCrumbs();
  if (view === "start") drawStart();
  else if (view === "new") drawNew();
  else if (view === "project") drawProject();
  else if (view === "journal") drawJournal();
  else if (view === "step") drawStep();
  else if (view === "series") drawSeriesPage(keep);
  else if (view === "mra") drawRunPage(keep);
  else if (view === "fsc" && !keep) loadFsc(target);
}

// ---- the numbers, read after the page is up ---------------------------------------------

async function followNumbers() {
  const key = `${live.place.project}/${live.place.branch}`;
  if (work.following === key) return;
  work.following = key;
  const stillHere = () => live.place && `${live.place.project}/${live.place.branch}` === key;
  try {
    for (;;) {
      const answer = await api(`/api/numbers/${key.split("/").map(encodeURIComponent).join("/")}`);
      if (!stillHere()) return;
      const before = work.numbers[key];
      work.numbers[key] = answer;
      const said = (one) => one && JSON.stringify([Object.values(one.series).map((s) => s.key || s.problems),
        one.reading, one.programs, one.problem]);
      if (said(before) !== said(answer)) onNumbers();
      if (!answer.reading) return;
      await new Promise((resolve) => setTimeout(resolve, 2000));
      if (!stillHere()) return;
    }
  } catch (error) {
    if (stillHere()) work.numbers[key] = { series: {}, reading: false, total: 0, problem: error.message };
  } finally {
    if (work.following === key) work.following = null;
    if (live.place && live.place.project && !stillHere()) followNumbers();
  }
}

function onNumbers() {
  const kind = live.place.kind;
  if (kind === "") drawProject();
  else if (kind === "step") drawStep();
  else if (kind === "series") drawSeriesFacts();
}

// What to say while the numbers are on their way; null once they are all in.
function numbersNote() {
  const numbers = numbersOf();
  if (!numbers) return "Reading the numbers of each tilt-series…";
  if (numbers.problem) return `The numbers could not be read: ${numbers.problem}`;
  if (numbers.programs === false) {
    return "The server is loading the report's libraries: seconds on most nodes, a few minutes " +
      "on one that has not read them before. The states and messages here are complete already.";
  }
  if (numbers.reading) {
    return `Reading the numbers of each tilt-series: ${Object.keys(numbers.series).length} of ` +
      `${numbers.total || "?"}…`;
  }
  return null;
}

// ---- polling -----------------------------------------------------------------------------

function pollSoon() {
  clearTimeout(work.timer);
  work.timer = setTimeout(poll, 50);
}

async function poll() {
  clearTimeout(work.timer);
  const base = live.base;
  let status = null;
  try {
    status = await api(base ? `${base}/api/status` : "/api/workspace");
  } catch (error) {
    live.failing = true;
    // 403: a server answers, but not to this page's sign-in: it is a new server (the
    // job was restarted), which open_dashboard gives a new link to.
    showConnection(error.status === 403
      ? "The server here was replaced by a new one, which does not accept this page's " +
        "sign-in" + (live.lastOk ? ` (the old one answered last at ${clock(live.lastOk)})` : "") +
        ": run open_dashboard again and use the link it prints. This page keeps what it showed."
      : `No answer from the server since ${clock(live.lastOk)} ` +
        (error.status ? `(${error.message}). ` : "(the tunnel or the network is down: " +
          "open_dashboard reopens its tunnel by itself while it runs; if it stopped, run " +
          "it again). ") +
        "The page keeps what it shows and asks again every few seconds.");
  }
  if (status) {
    if (live.failing) {
      live.failing = false;
      showConnection(`Connected again at ${clock(new Date())}.`, 8000, true);
    }
    live.lastOk = new Date();
    if (!base) {
      work.workspace = status;
      state.overview = status;
      $("checked").textContent = "connected";
    } else if (base === live.base) {
      await followStatus(status);
    }
  }
  clearTimeout(work.timer);
  work.timer = setTimeout(poll, document.hidden ? POLL_HIDDEN_MS : base ? POLL_MS : POLL_HIDDEN_MS);
}

async function followStatus(status) {
  const first = live.revision === undefined;
  const changed = !first && (status.revision !== live.revision
    || status.classification_revision !== live.mraRevision);
  if (changed && status.read) {
    try {
      await loadProject(live.place.project, true);
      draw_(true);
      followNumbers();
      showConnection(`New results, read at ${clock(new Date())}.`, 8000, true);
    } catch (error) {
      showConnection(`New results could not be read yet: ${error.message}`, 8000);
      return; // asked again at the next poll
    }
  }
  if (first || status.read) {
    live.revision = status.revision;
    live.mraRevision = status.classification_revision;
  }
  live.lane = status.lane;
  const lane = status.lane;
  const said = [];
  if (lane && lane.checked) {
    said.push(`Slurm checked ${ago(lane.checked)}`);
    if (lane.data) said.push(`${(lane.data.waiting || []).length} jobs queued`);
  } else if (lane && lane.running) {
    said.push("asking Slurm…");
  }
  if (lane && lane.error) said.push("the last Slurm check failed: point here for why");
  $("checked").textContent = said.join(" · ");
  $("checked").title = lane && lane.error ? lane.error : "";
  if (typeof drawJobs === "function") drawJobs();
  // A run on view: where it stands, from the server's copy, asked again once a minute.
  if (live.place.kind === "mra") loadRunStatus(live.place.target);
}

// ---- menus and the crumbs ----------------------------------------------------------------

function closeMenus(except = null) {
  for (const menu of document.querySelectorAll(".menu")) {
    if (menu !== except) {
      menu.hidden = true;
      menu.previousElementSibling.setAttribute("aria-expanded", "false");
    }
  }
}

// items: { head }, { rule }, or { text, note, to | act, on, square }.
function menuButton(button, items, right = false) {
  const menu = el("div", { class: right ? "menu right" : "menu", hidden: true });
  button.setAttribute("aria-haspopup", "true");
  button.setAttribute("aria-expanded", "false");
  button.addEventListener("click", () => {
    const open = menu.hidden;
    closeMenus(menu);
    if (open) {
      fill(menu, ...items().map((one) => {
        if (one.rule) return el("hr");
        if (one.head) return el("p", { class: "head" }, one.head);
        const inside = [one.square ? el("span", { class: `sq ${one.square}`, style: "margin-right:8px" }) : null,
          one.text, one.note ? el("small", {}, one.note) : null];
        const kind = `item${one.on ? " on" : ""}`;
        return one.to ? el("a", { class: kind, href: one.to, target: one.tab ? "_blank" : null,
          onclick: () => closeMenus() }, inside)
          : el("button", { type: "button", class: kind,
            onclick: () => { closeMenus(); one.act(); } }, inside);
      }));
    }
    menu.hidden = !open;
    button.setAttribute("aria-expanded", String(open));
  });
  return el("div", { class: "crumb-box" }, button, menu);
}

document.addEventListener("click", (event) => {
  if (!event.target.closest(".crumb-box")) closeMenus();
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  const open = [...document.querySelectorAll(".menu")].find((menu) => !menu.hidden);
  closeMenus();
  if (open) open.previousElementSibling.focus();
  hideTooltip();
});

const counted = (count, one, many = `${one}s`) => `${count.toLocaleString()} ${count === 1 ? one : many}`;

function projectItems() {
  const { workspace } = work;
  return [
    { head: `Projects in ${workspace.outputs}` },
    ...workspace.projects.map((one) => ({
      text: one.name, to: href(one.name), on: live.place.project === one.name,
      note: [counted(one.series, "tilt-series", "tilt-series"),
        one.branches.filter((name) => name !== "-").length
          ? `branch${one.branches.length === 1 ? "" : "es"} ${one.branches.map((name) =>
            name === "-" ? "without a label" : name).join(", ")}` : "no lane config",
        one.runs ? counted(one.runs, "MRA run") : null, one.opened ? one.path : null]
        .filter(Boolean).join(" · "),
    })),
    { rule: true },
    { text: "+ New project from a data folder…", to: "#new",
      note: "look at the data, then draft the first branch" },
    { text: "Open a project folder by path…", act: () => {
      location.hash = "#projects";
      setTimeout(() => $("open-path") && $("open-path").focus(), 100);
    }, note: "any folder with a registry (artifacts.json)" },
  ];
}

function branchItems() {
  const { kind, target } = live.place;
  const others = doc().branches;
  const keep = kind === "series" || kind === "step" ? [kind, target] : [];
  return [
    { head: "Branches: lane configs of this project" },
    ...others.map((one) => ({
      text: one.id === "-" ? "without a label" : one.id, on: one.id === live.place.branch,
      to: href(live.place.project, one.id, ...keep),
      note: [one.lane || "no lane config in this clone",
        one.tomograms_of ? `picks in the tomograms of ${one.tomograms_of}` : null]
        .filter(Boolean).join(" · "),
    })),
    { rule: true },
    { text: "+ New branch…", act: newBranch, note: "the assistant copies this lane and changes what you say" },
  ];
}

function newBranch() {
  const branch = branchOf();
  handToAssistant(`I want a new branch of the project ${doc().shown}` +
    (branch.lane ? `, starting from ${branch.lane} (branch ${branch.id})` : "") +
    ". What should differ: ");
}

const WHAT = { step: "step", series: "tilt-series", mra: "MRA run", fsc: "FSC", journal: "journal" };

function whatItems() {
  const document_ = doc();
  const branch = branchOf();
  const rows = branchRows(branch);
  const { kind, target } = live.place;
  return [
    { text: "The project page", to: branchHref(), on: !kind },
    rows.length ? { head: "Steps, every tilt-series" } : null,
    ...rows.map(({ row }) => ({ text: row.step, to: branchHref("step", row.step), square: worst(row) || " ",
      on: kind === "step" && target === row.step })),
    document_.series.length ? { head: "Tilt-series" } : null,
    ...document_.series.map((one) => ({ text: one, to: branchHref("series", one),
      square: worstOfSeries(rows, one) || " ", on: kind === "series" && target === one })),
    document_.runs.length ? { head: "MRA runs" } : null,
    ...document_.runs.map((one) => ({ text: one.name, on: kind === "mra" && target === one.name,
      to: href(live.place.project, one.branch || live.place.branch, "mra", one.name),
      note: `${one.finished} of ${one.planned} iterations` + (one.label ? ` · ${one.label}` : "") })),
    document_.fsc.length ? { head: "Resolution" } : null,
    ...document_.fsc.map((one) => ({ text: `${one} · FSC`, to: branchHref("fsc", one),
      on: kind === "fsc" && target === one })),
    { rule: true },
    { text: "Journal", to: branchHref("journal"), on: kind === "journal",
      note: counted(document_.journal, "entry", "entries") },
  ].filter(Boolean);
}

function crumb(label, value, items, kind = "") {
  const button = el("button", { type: "button", class: `crumb ${kind}` },
    el("small", {}, label), el("b", {}, `${value} ▾`));
  return menuButton(button, items);
}

function drawCrumbs() {
  const { place } = live;
  const parts = [crumb("project", place.kind === "new" ? "new" : place.project || "none", projectItems,
    place.project ? "" : "on")];
  if (place.project && doc()) {
    const sep = () => el("span", { class: "sep", "aria-hidden": "true" }, "/");
    parts.push(sep(), crumb("branch", place.branch === "-" ? "no label" : place.branch, branchItems));
    parts.push(sep(), place.kind
      ? crumb(WHAT[place.kind], place.target || "all", whatItems, "on")
      : crumb("series · step · run", "choose", whatItems, "add"));
    if (place.kind === "series") {
      const names = doc().series;
      const here = names.indexOf(place.target);
      const beside = (offset, text, said) => {
        const other = names[here + offset];
        return el("a", { class: "btn", "aria-label": other ? `${said} tilt-series, ${other}` : said,
          href: other ? branchHref("series", other) : null, style: other ? null : "opacity:.4" }, text);
      };
      parts.push(beside(-1, "◀", "Previous"), beside(1, "▶", "Next"));
    }
  }
  fill($("crumbs"), ...parts);
}

// ---- the tooltip: anything with data-tip --------------------------------------------------

function hideTooltip() { $("tooltip").hidden = true; }

function showTooltip(target) {
  const tip = $("tooltip");
  tip.textContent = target.dataset.tip;
  tip.hidden = false;
  const box = target.getBoundingClientRect();
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  tip.style.left = `${Math.max(8, Math.min(box.left, window.innerWidth - width - 8))}px`;
  tip.style.top = `${box.bottom + 8 + height > window.innerHeight ? Math.max(8, box.top - height - 8)
    : box.bottom + 8}px`;
}

for (const [enter, leave] of [["mouseover", "mouseout"], ["focusin", "focusout"]]) {
  document.addEventListener(enter, (event) => {
    const target = event.target.closest && event.target.closest("[data-tip]");
    if (target) showTooltip(target);
  });
  document.addEventListener(leave, (event) => {
    if (event.target.closest && event.target.closest("[data-tip]")) hideTooltip();
  });
}

// ---- the start --------------------------------------------------------------------------

async function start() {
  setStatus("Asking the server for its projects.");
  try {
    work.workspace = await api("/api/workspace");
  } catch (error) {
    setStatus(`${error.message} Trying again in a few seconds.`, true);
    setTimeout(start, 5000);
    return;
  }
  setStatus("");
  live.lastOk = new Date();
  state.overview = work.workspace; // what the viewers ask: viewer3d
  startChat(work.workspace.chat);
  window.addEventListener("hashchange", go);
  await go();
  poll();
}

start();
