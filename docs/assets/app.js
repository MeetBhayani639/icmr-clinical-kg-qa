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

function setLoading(title, detail = "") {
  const loading = document.getElementById("graph-loading");
  loading.hidden = false;
  loading.replaceChildren();
  const spinner = document.createElement("span");
  spinner.className = "loader";
  const heading = document.createElement("strong");
  heading.textContent = title;
  loading.append(spinner, heading);
  if (detail) {
    const note = document.createElement("small");
    note.textContent = detail;
    loading.append(note);
  }
}

function showError(message) {
  const loading = document.getElementById("graph-loading");
  loading.hidden = false;
  loading.replaceChildren();
  const text = document.createElement("strong");
  text.textContent = `Explorer data unavailable: ${message}`;
  loading.append(text);
}

async function loadJson(path, graphSnapshot = false) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 20_000);
  try {
    const response = await fetch(path, { signal: controller.signal });
    if (!response.ok) throw new Error(`Could not load ${path} (${response.status}).`);
    const value = await response.json();
    if (value.encoding !== "deflate-base64") return value;
    if (!("DecompressionStream" in window)) {
      throw new Error("This browser does not support decompression for the graph snapshot.");
    }
    if (graphSnapshot) {
      setLoading(
        `Decompressing ${value.counts.nodes.toLocaleString()} nodes...`,
        "Unpacking the static graph snapshot.",
      );
    }
    const bytes = Uint8Array.from(atob(value.payload), (character) => character.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    const decoded = JSON.parse(await new Response(stream).text());
    if (decoded.counts.nodes !== value.counts.nodes || decoded.counts.relationships !== value.counts.relationships) {
      throw new Error("Graph snapshot integrity check failed.");
    }
    return decoded;
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(`Timed out after 20 seconds while fetching ${path}.`);
    }
    throw error;
  } finally {
    window.clearTimeout(timeout);
  }
}

async function importWithTimeout(importer, description) {
  let timeout;
  try {
    return await Promise.race([
      importer(),
      new Promise((_, reject) => {
        timeout = window.setTimeout(
          () => reject(new Error(`Timed out after 20 seconds while loading ${description}.`)),
          20_000,
        );
      }),
    ]);
  } finally {
    window.clearTimeout(timeout);
  }
}

function showBenchmarkError(error) {
  const view = document.getElementById("benchmarks-view");
  const message = document.createElement("p");
  message.className = "snapshot-note";
  message.setAttribute("role", "alert");
  message.textContent = `Benchmark data unavailable: ${error.message}`;
  view.prepend(message);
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

setLoading("Downloading graph snapshot...", "This can take a few seconds on a first visit.");
loadJson("./data/benchmarks.json")
  .then(async (benchmarkData) => {
    if (!window.Chart) {
      throw new Error("Could not load Chart.js from the jsDelivr CDN.");
    }
    const { renderBenchmarks } = await import("./benchmarks.js");
    renderBenchmarks(benchmarkData);
  })
  .catch((error) => {
    showBenchmarkError(error);
    console.error("Could not load benchmark data:", error);
  });

try {
  const graphData = await loadJson("./data/graph_3d.json", true);
  setLoading("Building WebGL geometry...", "Drawing nodes first; relationships follow.");
  const { GraphExplorer } = await importWithTimeout(
    () => import("./graph.js"),
    "the graph renderer (Three.js CDN)",
  );
  new GraphExplorer(
    graphData,
    (status) => setLoading(status),
  );
} catch (error) {
  showError(error.message);
  console.error(error);
}
