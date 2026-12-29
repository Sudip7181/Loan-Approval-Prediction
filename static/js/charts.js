"use strict";

/* Helpers shared by the dashboard and the "How it works" page. */

const percent = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/* Tooltip, shown on hover and on keyboard focus. */
const tooltip = document.getElementById("tooltip");
function showTooltip(node, text) {
  tooltip.textContent = text;
  tooltip.hidden = false;
  const box = node.getBoundingClientRect();
  const left = box.left + box.width / 2 - tooltip.offsetWidth / 2;
  tooltip.style.left = `${Math.max(8, Math.min(left, innerWidth - tooltip.offsetWidth - 8))}px`;
  tooltip.style.top = `${Math.max(8, box.top - tooltip.offsetHeight - 6)}px`;
}

/* The tooltip shows the node's accessible name, so changing the name updates both. */
function describe(node, text) {
  node.tabIndex = 0;
  node.setAttribute("aria-label", text);
  const show = () => showTooltip(node, node.getAttribute("aria-label"));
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
