"use strict";

const GROUPS = [
  { key: "Credit_History", title: "Credit history", names: { 1: "Meets guidelines", 0: "Does not meet" } },
  { key: "Property_Area", title: "Property area" },
  { key: "Married", title: "Married" },
  { key: "Education", title: "Education" },
  { key: "Dependents", title: "Dependents" },
  { key: "Gender", title: "Gender" },
  { key: "Self_Employed", title: "Self-employed" },
  {
    key: "ApplicantIncome", title: "Applicant income (monthly)",
    bands: [[0, 3000, "Under 3,000"], [3000, 4000, "3,000 to 3,999"],
            [4000, 6000, "4,000 to 5,999"], [6000, Infinity, "6,000 and over"]],
  },
];
const MISSING_NAMES = {
  Gender: "Gender", Married: "Married", Dependents: "Dependents", Education: "Education",
  Self_Employed: "Self-employed", ApplicantIncome: "Applicant income",
  CoapplicantIncome: "Co-applicant income", LoanAmount: "Loan amount",
  Loan_Amount_Term: "Loan term", Credit_History: "Credit history", Property_Area: "Property area",
};
const SMALL_GROUP = 20;

const approved = (row) => row.Loan_Status === "Y";
const percent = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;
const plural = (n) => `${n.toLocaleString("en")} application${n === 1 ? "" : "s"}`;

function median(values) {
  const v = values.filter((x) => x !== null).sort((a, b) => a - b);
  if (!v.length) return null;
  const mid = v.length >> 1;
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/* Tooltip, shown on hover and on keyboard focus. */
const tooltip = document.getElementById("tooltip");
function describe(node, text) {
  node.tabIndex = 0;
  node.setAttribute("aria-label", text);
  const show = () => {
    tooltip.textContent = text;
    tooltip.hidden = false;
    const box = node.getBoundingClientRect();
    const left = box.left + box.width / 2 - tooltip.offsetWidth / 2;
    tooltip.style.left = `${Math.max(8, Math.min(left, innerWidth - tooltip.offsetWidth - 8))}px`;
    tooltip.style.top = `${Math.max(8, box.top - tooltip.offsetHeight - 6)}px`;
  };
  const hide = () => { tooltip.hidden = true; };
  node.addEventListener("mouseenter", show);
  node.addEventListener("focus", show);
  node.addEventListener("mouseleave", hide);
  node.addEventListener("blur", hide);
}

function tableView(headers, rows) {
  const details = el("details");
  details.append(el("summary", "", "Show as table"));
  const table = el("table", "data-table");
  const head = el("tr");
  headers.forEach((h) => head.append(el("th", "", h)));
  table.append(head);
  rows.forEach((cells) => {
    const tr = el("tr");
    cells.forEach((c) => tr.append(el("td", "", c)));
    table.append(tr);
  });
  details.append(table);
  return details;
}

/* Horizontal bars. Each row: {name, value 0..1, label, detail, faded}. */
function bars(rows, reference) {
  const chart = el("div", "bars");
  rows.forEach((row) => {
    const line = el("div", `bar-row${row.faded ? " faded" : ""}`);
    describe(line, row.detail);
    line.append(el("span", "bar-name", row.name));
    const track = el("span", "bar-track");
    const fill = el("span", "bar");
    fill.style.width = percent(row.value, 2);
    track.append(fill);
    if (reference !== undefined) {
      const mark = el("span", "reference");
      mark.style.left = percent(reference, 2);
      track.append(mark);
    }
    line.append(track, el("span", "bar-value", row.label));
    chart.append(line);
  });
  return chart;
}

function groupRows(rows, group) {
  const members = new Map();
  const add = (name, row) => {
    if (!members.has(name)) members.set(name, []);
    members.get(name).push(row);
  };
  if (group.bands) group.bands.forEach((band) => members.set(band[2], []));
  rows.forEach((row) => {
    const value = row[group.key];
    if (value === null) return;
    if (group.bands) add(group.bands.find(([lo, hi]) => value >= lo && value < hi)[2], row);
    else add(group.names ? group.names[value] : value, row);
  });
  const result = [...members].filter(([, list]) => list.length);
  if (!group.bands) result.sort((a, b) => String(a[0]).localeCompare(String(b[0])));
  if (group.names) result.sort((a) => (a[0] === group.names[1] ? -1 : 1));
  return result.map(([name, list]) => ({
    name, count: list.length, value: list.filter(approved).length / list.length,
  }));
}

function drawTiles(rows) {
  const amount = median(rows.map((r) => r.LoanAmount));
  const income = median(rows.map((r) => r.ApplicantIncome));
  const tiles = [
    ["Approval rate", rows.length ? percent(rows.filter(approved).length / rows.length, 1) : "–"],
    ["Applications", rows.length.toLocaleString("en")],
    ["Median monthly income", income === null ? "–" : Math.round(income).toLocaleString("en")],
    ["Median loan amount", amount === null ? "–" : `${Math.round(amount)}K`],
  ];
  document.getElementById("tiles").replaceChildren(...tiles.map(([label, value]) => {
    const tile = el("div", "tile");
    tile.append(el("div", "tile-label", label), el("div", "tile-value", value));
    return tile;
  }));
}

function drawRates(rows) {
  const overall = rows.filter(approved).length / (rows.length || 1);
  document.getElementById("rates").replaceChildren(...GROUPS.map((group) => {
    const card = el("section", "card-box");
    card.append(el("h3", "", group.title));
    const data = groupRows(rows, group);
    card.append(bars(data.map((d) => ({
      name: d.name, value: d.value, label: percent(d.value), faded: d.count < SMALL_GROUP,
      detail: `${d.name}: ${percent(d.value, 1)} of ${plural(d.count)} approved. Overall ${percent(overall, 1)}.`,
    })), overall));
    card.append(tableView(["Group", "Applications", "Approved"],
      data.map((d) => [d.name, d.count, percent(d.value, 1)])));
    return card;
  }));
}

function drawAmounts(rows) {
  const box = document.getElementById("amounts");
  const known = rows.filter((r) => r.LoanAmount !== null);
  const step = 50, last = 300;
  const bins = [];
  for (let lo = 0; lo <= last; lo += step) {
    const inside = known.filter((r) => r.LoanAmount >= lo && (lo === last || r.LoanAmount < lo + step));
    const yes = inside.filter(approved).length;
    bins.push({ name: lo === last ? `${lo}K+` : `${lo}–${lo + step}K`, yes, no: inside.length - yes });
  }
  const top = Math.max(1, ...bins.map((b) => b.yes + b.no));

  const legend = el("div", "legend");
  [["yes", "Approved"], ["no", "Rejected"]].forEach(([cls, name]) => {
    const item = el("span");
    item.append(el("i", `swatch ${cls}`), document.createTextNode(name));
    legend.append(item);
  });

  const chart = el("div", "columns");
  bins.forEach((b) => {
    const column = el("div", "column");
    describe(column, `${b.name}: ${b.yes} approved, ${b.no} rejected`);
    const stack = el("div", "stack");
    stack.append(el("span", "column-value", b.yes + b.no));
    [["no", b.no], ["yes", b.yes]].forEach(([cls, n]) => {
      if (!n) return;
      const part = el("span", `part ${cls}`);
      part.style.height = `${(200 * n) / top}px`;
      stack.append(part);
    });
    column.append(stack, el("span", "column-name", b.name));
    chart.append(column);
  });
  box.replaceChildren(el("h3", "", "Applications by loan amount"), legend, chart,
    tableView(["Loan amount", "Approved", "Rejected"], bins.map((b) => [b.name, b.yes, b.no])));
}

function drawModels() {
  const baseline = MODELS.find((m) => m.name === "Always approve").cv.accuracy;
  const card = document.getElementById("models");
  card.append(el("h3", "", "Accuracy, with always-approve as the dashed line"));
  card.append(bars(MODELS.map((m) => ({
    name: m.name, value: m.cv.accuracy, label: percent(m.cv.accuracy, 1),
    detail: `${m.name}: accuracy ${percent(m.cv.accuracy, 1)} (±${percent(m.cv_accuracy_std, 1)} between folds), `
      + `AUC ${m.cv.roc_auc.toFixed(2)}`,
  })), baseline));
  card.append(tableView(
    ["Model", "CV accuracy", "CV balanced accuracy", "CV AUC", "Test accuracy", "Test AUC"],
    MODELS.map((m) => [m.name, percent(m.cv.accuracy, 1), percent(m.cv.balanced_accuracy, 1),
      m.cv.roc_auc.toFixed(3), percent(m.test.accuracy, 1), m.test.roc_auc.toFixed(3)])));
}

function drawMissing(rows) {
  const data = Object.entries(MISSING_NAMES)
    .map(([key, name]) => ({ name, count: rows.filter((r) => r[key] === null).length }))
    .filter((d) => d.count)
    .sort((a, b) => b.count - a.count);
  const total = rows.length || 1;
  const card = document.getElementById("missing");
  card.replaceChildren(el("h3", "", "Share of applications with no answer"));
  if (!data.length) {
    card.append(el("p", "note", "No missing answers in this selection."));
    return;
  }
  card.append(bars(data.map((d) => ({
    name: d.name, value: d.count / total, label: percent(d.count / total, 1),
    detail: `${d.name}: missing in ${plural(d.count)}`,
  }))));
  card.append(tableView(["Answer", "Missing"], data.map((d) => [d.name, d.count])));
}

async function start() {
  drawModels();
  const response = await fetch(DATA_URL);
  if (!response.ok) throw new Error(`Loading applications failed: ${response.status}`);
  const all = await response.json();
  const filters = [...document.querySelectorAll("[data-filter]")];
  const draw = () => {
    const rows = all.filter((row) =>
      filters.every((f) => f.value === "" || String(row[f.dataset.filter]) === f.value));
    drawTiles(rows);
    drawRates(rows);
    drawAmounts(rows);
    drawMissing(rows);
  };
  filters.forEach((f) => f.addEventListener("change", draw));
  document.getElementById("reset").addEventListener("click", () => {
    filters.forEach((f) => { f.value = ""; });
    draw();
  });
  draw();
}

start().catch((error) => {
  console.error(error);
  document.getElementById("tiles").textContent = "The data could not be loaded. Please reload the page.";
});
