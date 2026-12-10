"use strict";

const form = document.querySelector("#filters");
const keyInput = document.querySelector("#gateway-key");
const startInput = document.querySelector("#start-date");
const endInput = document.querySelector("#end-date");
const message = document.querySelector("#message");
const messageTitle = document.querySelector("#message-title");
const messageDetail = document.querySelector("#message-detail");
const results = document.querySelector("#results");
const appliedRange = document.querySelector("#applied-range");
const modelCount = document.querySelector("#model-count");
const frontierCount = document.querySelector("#frontier-count");
const completionCount = document.querySelector("#completion-count");
const emptyRange = document.querySelector("#empty-range");
const metrics = document.querySelector("#model-metrics");
const rows = document.querySelector("#model-rows");
const chart = document.querySelector("#chart");
const chartContent = document.querySelector("#chart-content");
const chartEmpty = document.querySelector("#chart-empty");
const plot = document.querySelector("#plot");
const costTicks = document.querySelector("#cost-ticks");
const pointDetail = document.querySelector("#point-detail");

const today = new Date();
const end = new Date(today);
end.setUTCDate(today.getUTCDate() + 1);
const start = new Date(today);
start.setUTCDate(today.getUTCDate() - 6);
startInput.value = start.toISOString().slice(0, 10);
endInput.value = end.toISOString().slice(0, 10);

let activeRequest;

function showMessage(title, detail) {
  messageTitle.textContent = title;
  messageDetail.textContent = detail;
  message.hidden = false;
}

function hideResults() {
  results.hidden = true;
  for (const element of [appliedRange, modelCount, frontierCount, completionCount, pointDetail]) {
    element.textContent = "";
  }
  rows.replaceChildren();
  plot.replaceChildren();
  costTicks.replaceChildren();
}

function hasMeasurements(model) {
  return model.mean_estimated_cost_usd !== null && model.mean_primary_score !== null;
}

function paretoStatus(model, optimal) {
  if (optimal) {
    return "Pareto-optimal";
  }
  return hasMeasurements(model) ? "Dominated" : "Incomplete";
}

function modelRow(model, optimal) {
  const row = document.createElement("tr");
  const name = document.createElement("th");
  name.scope = "row";
  name.textContent = model.model;

  const statusCell = document.createElement("td");
  const status = document.createElement("span");
  status.className = "pareto-status";
  status.dataset.frontier = String(optimal);
  status.textContent = paretoStatus(model, optimal);
  statusCell.append(status);
  row.append(name, statusCell);

  const measurements = [
    model.p95_latency_ms,
    model.mean_estimated_cost_usd,
    model.mean_primary_score,
    model.completed,
    model.priced,
    model.judged,
  ];
  for (const value of measurements) {
    const cell = document.createElement("td");
    cell.textContent = value === null ? "—" : String(value);
    row.append(cell);
  }
  return row;
}

function plotMarker(model, optimal, x, y, offsetX, offsetY) {
  const point = document.createElement("button");
  point.type = "button";
  point.className = "plot-point";
  point.dataset.frontier = String(optimal);
  point.setAttribute("aria-label", model.model);
  point.style.setProperty("--x", `${x}%`);
  point.style.setProperty("--y", `${y}%`);
  point.style.setProperty("--offset-x", `${offsetX}px`);
  point.style.setProperty("--offset-y", `${offsetY}px`);

  function showPoint() {
    const name = document.createElement("strong");
    name.textContent = model.model;
    pointDetail.replaceChildren(
      name,
      ` · ${paretoStatus(model, optimal)}`,
      ` · ${model.mean_estimated_cost_usd} USD mean cost`,
      ` · ${model.mean_primary_score}/10 mean quality`,
      ` · ${model.p95_latency_ms} ms p95 latency`,
    );
  }

  point.addEventListener("focus", showPoint);
  point.addEventListener("click", showPoint);
  point.addEventListener("pointerenter", showPoint);
  return point;
}

function drawPlot(models, frontier) {
  const groups = new Map();
  let maxCost = 0;
  for (const model of models) {
    if (!hasMeasurements(model)) {
      continue;
    }
    const cost = Number(model.mean_estimated_cost_usd);
    const quality = model.mean_primary_score;
    maxCost = Math.max(maxCost, cost);
    const coordinate = `${cost}/${quality}`;
    if (!groups.has(coordinate)) {
      groups.set(coordinate, { cost, quality, models: [] });
    }
    groups.get(coordinate).models.push(model);
  }

  chartContent.hidden = groups.size === 0;
  chartEmpty.hidden = groups.size !== 0;
  if (groups.size === 0) {
    return;
  }

  const magnitude = maxCost === 0 ? 1 : 10 ** Math.floor(Math.log10(maxCost));
  const axisMax = maxCost === 0 ? 1 : Math.max(maxCost, Math.ceil(maxCost / magnitude) * magnitude);
  const tickFormatter = new Intl.NumberFormat("en", {
    maximumSignificantDigits: 3,
    notation: axisMax < 0.0001 || axisMax >= 10000 ? "scientific" : "standard",
    useGrouping: false,
  });
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((fraction) => {
    const tick = document.createElement("span");
    tick.style.setProperty("--position", `${fraction * 100}%`);
    tick.textContent = fraction === 0 ? "0" : tickFormatter.format(fraction * axisMax);
    return tick;
  });
  costTicks.replaceChildren(...ticks);
  pointDetail.textContent = "Select a marker to view its measurements.";

  const markers = document.createDocumentFragment();
  for (const { cost, quality, models: group } of groups.values()) {
    const x = 100 * (cost / axisMax);
    const y = 100 - quality * 10;
    // Keep coincident measurements individually selectable.
    const radius = group.length === 1 ? 0 : Math.min(20, Math.max(12, 3 * group.length));
    const rotation = x < 8 || x > 92 ? Math.PI / 2 : 0;
    group.forEach((model, index) => {
      const angle = index / group.length * 2 * Math.PI + rotation;
      markers.append(plotMarker(
        model, frontier.has(model.model), x, y,
        radius * Math.cos(angle), radius * Math.sin(angle),
      ));
    });
  }
  plot.replaceChildren(markers);
}

function renderAnalytics(data) {
  const frontier = new Set(data.frontier);
  const modelRows = document.createDocumentFragment();
  let completed = 0;
  for (const model of data.models) {
    modelRows.append(modelRow(model, frontier.has(model.model)));
    completed += model.completed;
  }
  rows.replaceChildren(modelRows);
  appliedRange.textContent = `${data.start.slice(0, 10)} to ${data.end.slice(0, 10)} · UTC · End date excluded`;
  modelCount.textContent = String(data.models.length);
  frontierCount.textContent = String(frontier.size);
  completionCount.textContent = String(completed);

  const empty = data.models.length === 0;
  emptyRange.hidden = !empty;
  metrics.hidden = empty;
  chart.hidden = empty;
  if (!empty) {
    drawPlot(data.models, frontier);
  }

  message.hidden = true;
  results.hidden = false;
}

for (const input of [startInput, endInput]) {
  input.addEventListener("input", () => endInput.setCustomValidity(""));
}

keyInput.addEventListener("input", () => {
  activeRequest?.abort();
  hideResults();
  if (keyInput.value) {
    showMessage("Refresh to view analytics", "Select the UTC dates for your report.");
  } else {
    showMessage("Enter a gateway API key", "Select a date range and refresh to view model metrics.");
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (startInput.value >= endInput.value) {
    endInput.setCustomValidity("Enter an end date after the start date.");
    endInput.reportValidity();
    return;
  }

  activeRequest?.abort();
  const request = new AbortController();
  activeRequest = request;
  hideResults();
  showMessage("Loading analytics", "Fetching completed requests for this date range.");

  const url = new URL("v1/analytics/pareto", window.location.href);
  url.search = new URLSearchParams({
    start: `${startInput.value}T00:00:00Z`,
    end: `${endInput.value}T00:00:00Z`,
  });

  try {
    const response = await fetch(url, {
      headers: {
        Accept: "application/json",
        Authorization: `Bearer ${keyInput.value.trim()}`,
      },
      cache: "no-store",
      credentials: "omit",
      signal: request.signal,
    });

    if (request.signal.aborted) {
      return;
    }
    if (response.status === 401) {
      showMessage("Gateway API key was rejected", "Check the key and refresh.");
      return;
    }
    if (!response.ok) {
      throw new Error(`Analytics request returned ${response.status}`);
    }
    const data = await response.json();
    if (!request.signal.aborted) {
      renderAnalytics(data);
    }
  } catch {
    if (!request.signal.aborted) {
      showMessage("Analytics could not load", "Refresh to try again.");
    }
  } finally {
    if (activeRequest === request) {
      activeRequest = undefined;
    }
  }
});
