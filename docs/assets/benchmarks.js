const COLORS = ["#61dfcb", "#85a9ff", "#ffcf70", "#ff858d", "#b695f7", "#4fc3d1", "#f4a261"];
const formatPercent = (value) => value === null || value === undefined ? "—" : `${(value * 100).toFixed(value === 1 || value === 0 ? 0 : 1)}%`;
const formatNumber = (value) => Number(value || 0).toLocaleString();

function addCell(row, value, className = "") {
  const cell = document.createElement("td");
  cell.textContent = value === null || value === undefined || value === "" ? "—" : String(value);
  if (className) cell.className = className;
  row.append(cell);
  return cell;
}

function card(label, value, note, emphasis = false) {
  const element = document.createElement("article");
  element.className = `kpi-card${emphasis ? " emphasis" : ""}`;
  const title = document.createElement("span");
  title.textContent = label;
  const number = document.createElement("strong");
  number.textContent = value;
  const caption = document.createElement("small");
  caption.textContent = note;
  element.append(title, number, caption);
  return element;
}

function buildKpis(data) {
  const graph = data.graph;
  const corpus = data.corpus;
  const retrieval = data.retrieval;
  const qa = data.live_qa;
  const metrics = [
    ["Unique nodes", formatNumber(graph.total_unique_nodes), `${formatNumber(graph.clinical_entity_nodes)} clinical · ${formatNumber(graph.structural_and_chunk_nodes)} structural/chunk`],
    ["Relationships", formatNumber(graph.total_relationships), "Read-only AuraDB snapshot"],
    ["Official ICMR corpus", `${formatNumber(corpus.total_official_pdfs)} PDFs`, `${formatNumber(corpus.total_official_pdf_pages)} pages`],
    ["Missing provenance", formatNumber(graph.nodes_missing_source_provenance), "Nodes + relationships"],
    ["Recall@5 & Top-1", `${formatPercent(retrieval.recall_at_5)} / ${formatPercent(retrieval.top_1_guideline_selection_rate)}`, `${retrieval.question_count} evaluated questions`, true],
    ["Out-of-scope abstention", formatPercent(retrieval.out_of_scope_abstention_rate), `${retrieval.out_of_scope_question_count}/${retrieval.out_of_scope_question_count} cases`, true],
    ["Live Q&A checks", `${qa.passed_count}/${qa.question_count}`, "Grounded answers and abstentions", true],
    ["Automated tests", `${data.tests.passed}/${data.tests.total}`, "Previously verified full suite"],
  ];
  const container = document.getElementById("kpi-grid");
  for (const [label, value, note, emphasis] of metrics) container.append(card(label, value, note, emphasis));
}

function buildCategoryTable(data) {
  const body = document.getElementById("category-metrics");
  const labels = {
    standard: "Standard",
    synonym: "Synonym",
    typo: "Typo",
    out_of_scope: "Out of scope",
  };
  for (const category of Object.keys(labels)) {
    const result = data.retrieval.categories[category];
    const row = document.createElement("tr");
    addCell(row, labels[category]);
    addCell(row, result.count);
    addCell(row, formatPercent(result.recall_at_5), "metric-good");
    addCell(row, formatPercent(result.top1), "metric-good");
    addCell(row, formatPercent(result.mrr), "metric-good");
    addCell(row, formatPercent(result.abstention_rate), "metric-neutral");
    body.append(row);
  }
}

function buildOutcomeMatrix(data) {
  const cases = data.retrieval.cases;
  const groups = [
    { title: "In scope", items: cases.filter((item) => item.category !== "out_of_scope") },
    { title: "Out of scope", items: cases.filter((item) => item.category === "out_of_scope") },
  ];
  const body = document.getElementById("outcome-matrix");
  for (const group of groups) {
    const row = document.createElement("tr");
    const evidence = group.items.filter((item) => item.hit_at_5).length;
    const top1 = group.items.filter((item) => item.top1 === true).length;
    const abstained = group.items.filter((item) => item.abstained).length;
    addCell(row, group.title);
    addCell(row, group.items.length);
    addCell(row, `${evidence}/${group.items.length}`);
    addCell(row, group.title === "In scope" ? `${top1}/${group.items.length}` : "Not applicable");
    addCell(row, `${abstained}/${group.items.length}`);
    addCell(row, group.title === "In scope" ? `${formatPercent(evidence / group.items.length)} evidence hit` : `${formatPercent(abstained / group.items.length)} abstention`, "metric-good");
    body.append(row);
  }
}

function buildRetrievalTable(data) {
  const body = document.getElementById("retrieval-cases");
  const search = document.getElementById("retrieval-search");
  const category = document.getElementById("retrieval-category");
  const render = () => {
    const query = search.value.toLocaleLowerCase();
    const selectedCategory = category.value;
    const filtered = data.retrieval.cases.filter((item) => {
      const haystack = `${item.question} ${item.expected_titles.join(" ")} ${item.specialty || ""}`.toLocaleLowerCase();
      return (!query || haystack.includes(query)) && (!selectedCategory || item.category === selectedCategory);
    });
    body.replaceChildren();
    for (const item of filtered) {
      const row = document.createElement("tr");
      addCell(row, item.question);
      addCell(row, item.category.replaceAll("_", " "));
      addCell(row, item.expected_titles.join("; "));
      addCell(row, item.category === "out_of_scope" ? "—" : formatPercent(item.hit_at_5 ? 1 : 0), item.hit_at_5 ? "metric-good" : "metric-neutral");
      addCell(row, item.rank_of_first_relevant ? `#${item.rank_of_first_relevant}` : "—");
      addCell(row, item.top1 === null ? "—" : item.top1 ? "Yes" : "No", item.top1 ? "metric-good" : "metric-neutral");
      body.append(row);
    }
    document.getElementById("retrieval-table-count").textContent = `${filtered.length} of ${data.retrieval.cases.length} cases`;
  };
  search.addEventListener("input", render);
  category.addEventListener("change", render);
  render();
}

function buildQaTable(data) {
  const body = document.getElementById("qa-cases");
  const search = document.getElementById("qa-search");
  const scope = document.getElementById("qa-scope");
  const render = () => {
    const query = search.value.toLocaleLowerCase();
    const selectedScope = scope.value;
    const filtered = data.live_qa.cases.filter((item) => {
      const haystack = `${item.question} ${item.matched_guideline || ""} ${item.answer}`.toLocaleLowerCase();
      return (!query || haystack.includes(query)) && (!selectedScope || item.expected_scope === selectedScope);
    });
    body.replaceChildren();
    for (const item of filtered) {
      const row = document.createElement("tr");
      const questionCell = document.createElement("td");
      const question = document.createElement("strong");
      question.textContent = item.question;
      const details = document.createElement("details");
      details.className = "case-detail";
      const summary = document.createElement("summary");
      summary.textContent = "Show full answer";
      const answer = document.createElement("div");
      answer.className = "case-answer";
      answer.textContent = item.answer;
      details.append(summary, answer);
      questionCell.append(question, details);
      row.append(questionCell);
      addCell(row, item.expected_scope.replaceAll("_", " "));
      addCell(row, item.matched_guideline || "—");
      addCell(row, `${formatNumber(item.retrieved_graph_entity_count)} entities · ${formatNumber(item.retrieved_graph_relationship_count)} relationships`);
      const citationCell = addCell(row, `${item.unique_citation_count} unique · ${item.citation_count} instances`);
      citationCell.title = item.unique_citations.join("\n");
      addCell(row, `${Number(item.latency_ms).toLocaleString()} ms`);
      addCell(row, item.abstained ? "Abstained" : item.passed ? "Passed" : "Failed", item.abstained ? "status-abstain" : item.passed ? "status-pass" : "");
      body.append(row);
    }
    document.getElementById("qa-table-count").textContent = `${filtered.length} of ${data.live_qa.cases.length} checks`;
  };
  search.addEventListener("input", render);
  scope.addEventListener("change", render);
  render();
}

function makeChart(id, config) {
  if (!window.Chart) return;
  const canvas = document.getElementById(id);
  if (canvas) new window.Chart(canvas, config);
}

function buildCharts(data) {
  const commonOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { labels: { color: "#aebbd0", boxWidth: 10, font: { size: 9 } } },
      tooltip: { backgroundColor: "#111b2a", titleColor: "#e8eef8", bodyColor: "#c4d0df", borderColor: "#30415a", borderWidth: 1 },
    },
    scales: {
      x: { ticks: { color: "#91a2b9", font: { size: 8 } }, grid: { color: "#26364d70" } },
      y: { beginAtZero: true, ticks: { color: "#91a2b9", font: { size: 8 } }, grid: { color: "#26364d70" } },
    },
  };
  makeChart("progression-chart", {
    type: "bar",
    data: {
      labels: data.retrieval_progression.map((item) => item.stage),
      datasets: [{ label: "Recall@5", data: data.retrieval_progression.map((item) => item.recall_at_5), backgroundColor: COLORS.slice(0, 3), borderRadius: 5 }],
    },
    options: { ...commonOptions, scales: { ...commonOptions.scales, y: { ...commonOptions.scales.y, max: 1, ticks: { ...commonOptions.scales.y.ticks, callback: (value) => `${Math.round(value * 100)}%` } } } },
  });
  const labelEntries = Object.entries(data.graph.node_count_by_label);
  makeChart("node-chart", {
    type: "doughnut",
    data: { labels: labelEntries.map(([label]) => label), datasets: [{ data: labelEntries.map(([, count]) => count), backgroundColor: labelEntries.map((_, index) => COLORS[index % COLORS.length]), borderColor: "#111b2a", borderWidth: 2 }] },
    options: { ...commonOptions, cutout: "62%", plugins: { ...commonOptions.plugins, legend: { position: "right", labels: { color: "#aebbd0", boxWidth: 8, padding: 8, font: { size: 8 } } } } },
  });
  const relationshipEntries = Object.entries(data.graph.relationship_count_by_type).sort((a, b) => a[1] - b[1]);
  makeChart("relationship-chart", {
    type: "bar",
    data: { labels: relationshipEntries.map(([name]) => name), datasets: [{ label: "Relationships", data: relationshipEntries.map(([, count]) => count), backgroundColor: "#85a9ffb5", borderRadius: 3 }] },
    options: { ...commonOptions, indexAxis: "y", plugins: { ...commonOptions.plugins, legend: { display: false } }, scales: { x: commonOptions.scales.y, y: { ...commonOptions.scales.x, grid: { display: false } } } },
  });
  const qaCases = data.live_qa.cases;
  makeChart("qa-chart", {
    type: "bar",
    data: {
      labels: qaCases.map((item) => item.question.length > 30 ? `${item.question.slice(0, 27)}…` : item.question),
      datasets: [
        { type: "bar", label: "Latency (ms)", data: qaCases.map((item) => item.latency_ms), backgroundColor: qaCases.map((item) => item.abstained ? "#f4c66b99" : "#61dfcb99"), yAxisID: "y", borderRadius: 4 },
        { type: "line", label: "Unique citations", data: qaCases.map((item) => item.unique_citation_count), borderColor: "#85a9ff", backgroundColor: "#85a9ff", yAxisID: "y1", tension: 0.25, pointRadius: 3 },
      ],
    },
    options: {
      ...commonOptions,
      scales: {
        x: { ...commonOptions.scales.x, ticks: { ...commonOptions.scales.x.ticks, maxRotation: 25, minRotation: 0 } },
        y: { ...commonOptions.scales.y, title: { display: true, text: "Latency (ms)", color: "#91a2b9", font: { size: 8 } } },
        y1: { position: "right", beginAtZero: true, grid: { drawOnChartArea: false }, ticks: { color: "#91a2b9", font: { size: 8 } }, title: { display: true, text: "Unique citations", color: "#91a2b9", font: { size: 8 } } },
      },
    },
  });
}

export function renderBenchmarks(data) {
  buildKpis(data);
  buildCategoryTable(data);
  buildOutcomeMatrix(data);
  buildRetrievalTable(data);
  buildQaTable(data);
  buildCharts(data);
}
