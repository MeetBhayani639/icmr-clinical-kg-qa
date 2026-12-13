import { GraphExplorer } from "./graph.js";
import { renderBenchmarks } from "./benchmarks.js";

const queryParams = new URLSearchParams(window.location.search);
const embedMode = queryParams.get("embed") === "1";
if (embedMode) {
  document.documentElement.classList.add("embed-mode");
  const requestedView = queryParams.get("view");
  const activeView = requestedView === "benchmarks" ? "benchmarks-view" : "graph-view";
  document.querySelectorAll(".nav-button").forEach((button) => {
    button.classList.toggle("active", button.dataset.view === activeView);
  });
  document.querySelectorAll(".view").forEach((view) => {
    view.classList.toggle("active-view", view.id === activeView);
  });
}

async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status}).`);
  const value = await response.json();
  if (value.encoding !== "deflate-base64") return value;
  if (!("DecompressionStream" in window)) {
    throw new Error("This browser does not support decompression for the graph snapshot.");
  }
  const bytes = Uint8Array.from(atob(value.payload), (character) => character.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  const decoded = JSON.parse(await new Response(stream).text());
  if (decoded.counts.nodes !== value.counts.nodes || decoded.counts.relationships !== value.counts.relationships) {
    throw new Error("Graph snapshot integrity check failed.");
  }
  return decoded;
}

function showError(message) {
  const loading = document.getElementById("graph-loading");
  if (loading) {
    loading.innerHTML = "";
    const text = document.createElement("strong");
    text.textContent = message;
    loading.append(text);
  }
}

document.querySelectorAll(".nav-button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".nav-button").forEach((item) => item.classList.remove("active"));
    document.querySelectorAll(".view").forEach((item) => item.classList.remove("active-view"));
    button.classList.add("active");
    document.getElementById(button.dataset.view).classList.add("active-view");
    window.dispatchEvent(new Event("resize"));
  });
});

try {
  const [graphData, benchmarkData] = await Promise.all([
    loadJson("./data/graph_3d.json"),
    loadJson("./data/benchmarks.json"),
  ]);
  new GraphExplorer(graphData);
  renderBenchmarks(benchmarkData);
} catch (error) {
  showError(`Explorer data unavailable: ${error.message}`);
  console.error(error);
}
