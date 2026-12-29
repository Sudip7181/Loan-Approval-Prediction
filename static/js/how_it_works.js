"use strict";

const SHOWN_LEVELS = 4;
const SLOT = 150, BOX = 140, BOX_HEIGHT = 66, LEVEL_HEIGHT = 112;
const OPTIONS = { ...CATEGORIES, Credit_History: { "Does not meet": 0, "Meets guidelines": 1 } };
const UNITS = { LoanAmount: "K", Loan_Amount_Term: " months" };

let forest, answers, treeIndex = 6; // tree 7 gives a clear answer for the applicant shown first

function svg(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
  if (text !== undefined) node.textContent = text;
  return node;
}

/* The answers that lead to one side of a split, in words. */
function condition(feature, threshold, goesLeft) {
  const name = forest.features[feature];
  if (OPTIONS[name]) {
    return Object.entries(OPTIONS[name])
      .filter(([, value]) => (value <= threshold) === goesLeft)
      .map(([text]) => text).join(", ");
  }
  // The lowest number that goes right is above the threshold, so show both sides as is.
  const limit = threshold.toLocaleString("en", { maximumFractionDigits: 1 });
  return `${goesLeft ? "up to" : "over"} ${limit}${UNITS[name] || ""}`;
}

function follow(tree) {
  const path = [0];
  for (let node = 0; tree.feature[node] >= 0; path.push(node)) {
    const goesLeft = answers[forest.features[tree.feature[node]]] <= tree.threshold[node];
    node = goesLeft ? tree.left[node] : tree.right[node];
  }
  return path;
}

function drawTree(tree, path) {
  const width = SLOT * 2 ** (SHOWN_LEVELS - 1);
  const height = LEVEL_HEIGHT * (SHOWN_LEVELS - 1) + BOX_HEIGHT + 24;
  const picture = svg("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img",
    "aria-label": `Tree ${treeIndex + 1}, first ${SHOWN_LEVELS} levels. The applicant's path is listed below.` });
  const lines = svg("g", {}), boxes = svg("g", {});
  picture.append(lines, boxes);

  const place = (node, level, slot, reason) => {
    const x = (slot + 0.5) * (width / 2 ** level);
    const y = level * LEVEL_HEIGHT + 2;
    const onPath = path.includes(node);
    const leaf = tree.feature[node] < 0;
    const box = svg("g", { class: `tree-box${onPath ? " on-path" : ""}`,
      transform: `translate(${x - BOX / 2} ${y})` });
    box.append(
      svg("rect", { width: BOX, height: BOX_HEIGHT, rx: 6 }),
      svg("text", { x: 8, y: 16, class: "reason" }, reason),
      svg("text", { x: 8, y: 34, class: "question" }, leaf ? "Answer" : `${LABELS[forest.features[tree.feature[node]]]}?`),
      svg("text", { x: 8, y: 52, class: "share" }, percent(tree.approved[node])),
      svg("rect", { x: 46, y: 44, width: BOX - 54, height: 8, rx: 2, class: "share-track" }),
      svg("rect", { x: 46, y: 44, width: (BOX - 54) * tree.approved[node], height: 8, rx: 2, class: "share-bar" }));
    boxes.append(box);
    if (leaf) return;
    if (level === SHOWN_LEVELS - 1) {
      boxes.append(svg("text", { x, y: y + BOX_HEIGHT + 16, class: "more" }, "more questions"));
      return;
    }
    [[tree.left[node], true], [tree.right[node], false]].forEach(([child, isLeft]) => {
      const childSlot = slot * 2 + (isLeft ? 0 : 1);
      const childX = (childSlot + 0.5) * (width / 2 ** (level + 1));
      const line = svg("path", { class: onPath && path.includes(child) ? "branch on-path" : "branch",
        d: `M${x} ${y + BOX_HEIGHT} C${x} ${y + LEVEL_HEIGHT - 14} ${childX} ${y + BOX_HEIGHT + 14} ${childX} ${y + LEVEL_HEIGHT}` });
      lines.append(line);
      place(child, level + 1, childSlot, condition(tree.feature[node], tree.threshold[node], isLeft));
    });
  };
  place(0, 0, 0, "Start");
  const view = document.getElementById("tree");
  view.replaceChildren(picture);
  // On a narrow screen, scroll sideways to the last box of the path that is drawn.
  const boxesOnPath = [...picture.querySelectorAll(".tree-box.on-path")];
  const target = boxesOnPath.pop().getBoundingClientRect();
  view.scrollLeft = target.left + target.width / 2 - view.getBoundingClientRect().left - view.clientWidth / 2;

  document.getElementById("path").replaceChildren(...path.slice(1).map((node, i) => {
    const parent = path[i];
    const feature = tree.feature[parent];
    const side = condition(feature, tree.threshold[parent], tree.left[parent] === node);
    return el("li", "", `${LABELS[forest.features[feature]]}: ${side}. `
      + `${percent(tree.approved[node])} of these were approved.`);
  }));
}

function drawVotes(votes, average) {
  const yes = votes.filter((p) => p >= 0.5).length;
  document.getElementById("votes-title").textContent =
    `${yes} of ${votes.length} trees lean to approve. Their average is ${percent(average)}: `
    + `likely ${average >= 0.5 ? "approved" : "rejected"}.`;
  const box = document.getElementById("votes");
  if (!box.children.length) {
    votes.forEach((_, i) => {
      const square = el("button");
      square.type = "button";
      describe(square, "");
      square.addEventListener("click", () => { treeIndex = i; draw(); });
      box.append(square);
    });
  }
  votes.forEach((p, i) => {
    const square = box.children[i];
    square.className = p >= 0.5 ? "yes" : "no";
    square.setAttribute("aria-label", `Tree ${i + 1}: ${percent(p)} chance of approval`);
    square.setAttribute("aria-pressed", i === treeIndex);
  });
}

function drawAverage(votes) {
  let sum = 0;
  const averages = votes.map((p, i) => (sum += p) / (i + 1));
  const width = innerWidth < 600 ? 420 : 1000;
  const height = 260, left = 50, right = 60, top = 12, bottom = 40;
  const x = (i) => left + (i / (votes.length - 1)) * (width - left - right);
  const y = (p) => top + (1 - p) * (height - top - bottom);
  const last = averages.length - 1;

  const picture = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "line-chart", role: "img",
    "aria-label": `Average after each tree. It ends at ${percent(averages[last])}.` });
  [0, 0.25, 0.5, 0.75, 1].forEach((p) => picture.append(
    svg("line", { x1: left, x2: width - right, y1: y(p), y2: y(p), class: p === 0.5 ? "cutoff" : "grid" }),
    svg("text", { x: left - 8, y: y(p) + 4, "text-anchor": "end" }, percent(p))));
  [1, 25, 50, 75, 100].forEach((n) => picture.append(
    svg("text", { x: x(n - 1), y: height - 20, "text-anchor": "middle" }, n)));
  picture.append(
    svg("text", { x: (left + width - right) / 2, y: height - 2, "text-anchor": "middle" }, "Number of trees"),
    svg("polyline", { class: "average", points: averages.map((p, i) => `${x(i)},${y(p)}`).join(" ") }),
    svg("text", { x: x(last) + 10, y: y(averages[last]) + 4, class: "end-label" }, percent(averages[last])));
  const dot = svg("circle", { r: 5, cx: x(last), cy: y(averages[last]), class: "average-dot" });
  picture.append(dot);

  const move = (event) => {
    const box = picture.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * width;
    const i = Math.max(0, Math.min(last, Math.round(((at - left) / (width - left - right)) * last)));
    dot.setAttribute("cx", x(i));
    dot.setAttribute("cy", y(averages[i]));
    showTooltip(dot, `After ${i + 1} tree${i ? "s" : ""}: ${percent(averages[i], 1)}`);
  };
  picture.addEventListener("pointermove", move);
  picture.addEventListener("pointerleave", () => {
    dot.setAttribute("cx", x(last));
    dot.setAttribute("cy", y(averages[last]));
    tooltip.hidden = true;
  });
  document.getElementById("average").replaceChildren(
    el("h3", "", "Average chance of approval as trees are added"), picture,
    tableView(["Trees", "Average"], [1, 5, 10, 25, 50, 100].map((n) => [n, percent(averages[n - 1], 1)])));
}

function drawImportance() {
  const rows = forest.features
    .map((name, i) => ({ name: LABELS[name], share: forest.importance[i] }))
    .sort((a, b) => b.share - a.share);
  const top = rows[0].share;
  document.getElementById("importance").append(
    el("h3", "", "Share of the forest's learning"),
    bars(rows.map((r) => ({ name: r.name, value: r.share / top, label: percent(r.share),
      detail: `${r.name}: ${percent(r.share, 1)}` }))),
    tableView(["Answer", "Share"], rows.map((r) => [r.name, percent(r.share, 1)])));
}

function draw() {
  const paths = forest.trees.map(follow);
  const votes = paths.map((path, i) => forest.trees[i].approved[path[path.length - 1]]);
  const average = votes.reduce((a, b) => a + b) / votes.length;
  document.getElementById("tree-number").value = treeIndex;
  drawTree(forest.trees[treeIndex], paths[treeIndex]);
  drawVotes(votes, average);
  drawAverage(votes);
}

async function start() {
  const response = await fetch(FOREST_URL);
  if (!response.ok) throw new Error(`Loading the forest failed: ${response.status}`);
  forest = await response.json();

  const inputs = [...document.querySelectorAll("[data-answer]")];
  answers = Object.fromEntries(inputs.map((input) => [input.dataset.answer, Number(input.value)]));
  inputs.forEach((input) => input.addEventListener("input", () => {
    if (!input.checkValidity()) return; // keep the last valid answer while typing
    answers[input.dataset.answer] = Number(input.value);
    draw();
  }));

  const picker = document.getElementById("tree-number");
  forest.trees.forEach((_, i) => picker.append(new Option(`${i + 1} of ${forest.trees.length}`, i)));
  const step = (by) => {
    treeIndex = (treeIndex + by + forest.trees.length) % forest.trees.length;
    draw();
  };
  picker.addEventListener("change", () => { treeIndex = Number(picker.value); draw(); });
  document.getElementById("previous").addEventListener("click", () => step(-1));
  document.getElementById("next").addEventListener("click", () => step(1));

  drawImportance();
  draw();
}

start().catch((error) => {
  console.error(error);
  document.getElementById("tree").textContent = "The model could not be loaded. Please reload the page.";
});
