import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const LABEL_COLORS = {
  Organization: "#a7b3c7",
  Specialty: "#ffcf70",
  Guideline: "#85a9ff",
  Workflow: "#9b8cff",
  Section: "#7189a7",
  ClinicalChunk: "#4b6786",
  Disease: "#ff858d",
  ICD10Code: "#b695f7",
  Symptom: "#f4a261",
  ClinicalFinding: "#f6bd60",
  DiagnosticTest: "#4fc3d1",
  Medication: "#62d6ab",
  Treatment: "#48c9a5",
  Recommendation: "#8bd17c",
  Contraindication: "#f07178",
  RedFlag: "#ff667a",
  ReferralCriteria: "#e5aa54",
};
const CLINICAL_LABELS = new Set([
  "Disease", "ICD10Code", "Symptom", "ClinicalFinding", "DiagnosticTest",
  "Medication", "Treatment", "Recommendation", "Contraindication", "RedFlag",
  "ReferralCriteria",
]);
const SEARCH_LABEL_ORDER = [
  "Disease", "Guideline", "Workflow", "Symptom", "ClinicalFinding", "DiagnosticTest",
  "Medication", "Treatment", "Recommendation", "Contraindication", "RedFlag",
  "ReferralCriteria", "ICD10Code", "Section", "ClinicalChunk", "Specialty", "Organization",
];

function colorForLabel(label) {
  return new THREE.Color(LABEL_COLORS[label] || "#85a9ff");
}

function safeOfficialUrl(value) {
  if (!value) return null;
  try {
    const url = new URL(value);
    if (url.protocol !== "https:" || !/(^|\.)icmr\.(gov\.in|nic\.in|org\.in)$/i.test(url.hostname)) return null;
    return url.href;
  } catch {
    return null;
  }
}

export class GraphExplorer {
  constructor(data, onStatus = () => {}) {
    this.data = data;
    this.nodes = data.nodes.map((row) => ({
      id: row[0],
      label: data.labels[row[1]],
      name: row[2],
      specialty: row[3] < 0 ? "" : data.specialties[row[3]],
      documentId: row[4],
      documentTitle: row[5],
      page: row[6],
      sourceUrl: row[7],
      position: new THREE.Vector3(row[8], row[9], row[10]),
    }));
    this.edges = data.relationships;
    this.adjacency = [];
    this.selectedLabels = new Set(data.labels);
    this.selectedSpecialty = "";
    this.preset = "all";
    this.focusIndex = -1;
    this.renderToNode = [];
    this.visibleSet = new Uint8Array(this.nodes.length);
    this.canvas = document.getElementById("graph-canvas");
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0c1522");
    this.camera = new THREE.PerspectiveCamera(54, 1, 0.1, 2000);
    this.camera.position.set(0, 10, 260);
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: false, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.minDistance = 25;
    this.controls.maxDistance = 900;
    this.pointCloud = null;
    this.lines = null;
    this.lineMaterial = new THREE.LineBasicMaterial({ color: "#637b99", transparent: true, opacity: 0.18 });
    this.scene.add(new THREE.AmbientLight("#ffffff", 0.8));
    this.raycaster = new THREE.Raycaster();
    this.raycaster.params.Points.threshold = 2.8;
    this.pointer = new THREE.Vector2();
    this.createControls();
    this.createFilters();
    this.resize();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(this.canvas.parentElement);
    window.addEventListener("resize", () => this.resize());
    this.canvas.addEventListener("click", (event) => this.pick(event));
    this.updateVisibleNodes();
    this.rebuildNodes();
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        onStatus(`Building ${data.counts.relationships.toLocaleString()} relationships...`);
        this.buildAdjacency();
        this.rebuildEdges();
        this.renderer.render(this.scene, this.camera);
        document.getElementById("graph-loading").hidden = true;
        this.animate();
      });
    });
    document.getElementById("graph-count").textContent =
      `${data.counts.nodes.toLocaleString()} · ${data.counts.relationships.toLocaleString()}`;
  }

  createControls() {
    document.querySelectorAll(".preset-button").forEach((button) => {
      button.addEventListener("click", () => {
        this.preset = button.dataset.preset;
        document.querySelectorAll(".preset-button").forEach((item) => item.classList.toggle("active", item === button));
        this.rebuild();
      });
    });
    document.getElementById("specialty-filter").addEventListener("change", (event) => {
      this.selectedSpecialty = event.target.value;
      this.rebuild();
    });
    document.getElementById("edge-opacity").addEventListener("input", (event) => {
      const value = Number(event.target.value) / 100;
      document.getElementById("edge-opacity-value").value = `${event.target.value}%`;
      this.lineMaterial.opacity = value;
    });
    document.getElementById("camera-mode").addEventListener("change", (event) => {
      this.controls.enableRotate = !event.target.checked;
      this.controls.screenSpacePanning = event.target.checked;
      if (event.target.checked) {
        const target = this.controls.target.clone();
        const distance = this.camera.position.distanceTo(target);
        this.camera.up.set(0, 1, 0);
        this.camera.position.set(target.x, target.y, target.z + distance);
        this.camera.lookAt(target);
      }
    });
    const search = () => this.searchNode();
    document.getElementById("search-node").addEventListener("click", search);
    document.getElementById("node-search").addEventListener("keydown", (event) => {
      if (event.key === "Enter") search();
    });
    document.getElementById("toggle-labels").addEventListener("click", () => {
      const allSelected = this.selectedLabels.size === this.data.labels.length;
      this.selectedLabels = allSelected ? new Set() : new Set(this.data.labels);
      document.querySelectorAll(".label-filter").forEach((checkbox) => {
        checkbox.checked = this.selectedLabels.has(checkbox.value);
      });
      this.rebuild();
    });
    document.getElementById("reset-view").addEventListener("click", () => this.reset());
  }

  createFilters() {
    const labelsContainer = document.getElementById("label-filters");
    for (const label of this.data.labels) {
      const option = document.createElement("label");
      option.className = "label-option";
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.className = "label-filter";
      checkbox.value = label;
      checkbox.checked = true;
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) this.selectedLabels.add(label);
        else this.selectedLabels.delete(label);
        this.rebuild();
      });
      const swatch = document.createElement("i");
      swatch.className = "label-swatch";
      swatch.style.backgroundColor = LABEL_COLORS[label] || "#85a9ff";
      const text = document.createElement("span");
      text.textContent = `${label} (${this.data.counts.by_label?.[label] ?? ""})`;
      option.append(checkbox, swatch, text);
      labelsContainer.append(option);
    }
    const select = document.getElementById("specialty-filter");
    for (const specialty of this.data.specialties) {
      const option = document.createElement("option");
      option.value = specialty;
      option.textContent = specialty;
      select.append(option);
    }
  }

  isVisible(index) {
    const node = this.nodes[index];
    if (!this.selectedLabels.has(node.label)) return false;
    if (this.preset === "clinical" && !CLINICAL_LABELS.has(node.label)) return false;
    return !this.selectedSpecialty || node.specialty === this.selectedSpecialty;
  }

  rebuild() {
    this.updateVisibleNodes();
    this.rebuildNodes();
    this.rebuildEdges();
  }

  updateVisibleNodes() {
    const visible = [];
    this.visibleSet.fill(0);
    for (let index = 0; index < this.nodes.length; index += 1) {
      if (this.isVisible(index)) {
        visible.push(index);
        this.visibleSet[index] = 1;
      }
    }
    this.renderToNode = visible;
  }

  rebuildNodes() {
    const visible = this.renderToNode;
    const positions = new Float32Array(visible.length * 3);
    const colors = new Float32Array(visible.length * 3);
    const highlighted = new Set();
    if (this.focusIndex >= 0) {
      highlighted.add(this.focusIndex);
      for (const [neighbor] of this.adjacency[this.focusIndex]) highlighted.add(neighbor);
    }
    for (let rendered = 0; rendered < visible.length; rendered += 1) {
      const index = visible[rendered];
      const node = this.nodes[index];
      const point = node.position;
      positions.set([point.x, point.y, point.z], rendered * 3);
      let color = colorForLabel(node.label);
      if (this.focusIndex >= 0 && !highlighted.has(index)) color = color.lerp(new THREE.Color("#172337"), 0.78);
      if (index === this.focusIndex) color = new THREE.Color("#ffffff");
      else if (highlighted.has(index) && this.focusIndex >= 0) color = new THREE.Color("#61dfcb");
      colors.set([color.r, color.g, color.b], rendered * 3);
    }
    if (this.pointCloud) {
      this.scene.remove(this.pointCloud);
      this.pointCloud.geometry.dispose();
      this.pointCloud.material.dispose();
    }
    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    pointGeometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    this.pointCloud = new THREE.Points(
      pointGeometry,
      new THREE.PointsMaterial({ size: 2.2, vertexColors: true, sizeAttenuation: true }),
    );
    this.scene.add(this.pointCloud);

    this.updateVisibleCount();
  }

  rebuildEdges() {
    const linePositions = [];
    for (const [source, target] of this.edges) {
      if (!this.visibleSet[source] || !this.visibleSet[target]) continue;
      const a = this.nodes[source].position;
      const b = this.nodes[target].position;
      linePositions.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
    if (this.lines) {
      this.scene.remove(this.lines);
      this.lines.geometry.dispose();
    }
    const lineGeometry = new THREE.BufferGeometry();
    lineGeometry.setAttribute("position", new THREE.Float32BufferAttribute(linePositions, 3));
    this.lines = new THREE.LineSegments(lineGeometry, this.lineMaterial);
    this.scene.add(this.lines);
    this.updateVisibleCount();
  }

  buildAdjacency() {
    this.adjacency = Array.from({ length: this.nodes.length }, () => []);
    for (const [source, target, type] of this.edges) {
      this.adjacency[source].push([target, type]);
      this.adjacency[target].push([source, type]);
    }
  }

  updateVisibleCount() {
    document.getElementById("visible-count").textContent =
      `${this.renderToNode.length.toLocaleString()} nodes · ${this.lines?.geometry.getAttribute("position").count / 2 || 0} edges visible`;
    document.getElementById("toggle-labels").textContent =
      this.selectedLabels.size === this.data.labels.length ? "None" : "All";
  }

  resize() {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  animate() {
    requestAnimationFrame(() => this.animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  pick(event) {
    const bounds = this.canvas.getBoundingClientRect();
    this.pointer.x = ((event.clientX - bounds.left) / bounds.width) * 2 - 1;
    this.pointer.y = -((event.clientY - bounds.top) / bounds.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObject(this.pointCloud, false)[0];
    if (hit) this.selectNode(this.renderToNode[hit.index]);
  }

  searchNode() {
    const query = document.getElementById("node-search").value.trim().toLocaleLowerCase();
    const status = document.getElementById("search-status");
    if (!query) {
      status.textContent = "Enter a node name or document title.";
      return;
    }
    const escaped = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const wordPattern = new RegExp(`(^|[^\\p{L}\\p{N}])${escaped}($|[^\\p{L}\\p{N}])`, "iu");
    let index = -1;
    let bestScore = Infinity;
    for (let candidate = 0; candidate < this.nodes.length; candidate += 1) {
      const node = this.nodes[candidate];
      const name = node.name.toLocaleLowerCase();
      const title = node.documentTitle.toLocaleLowerCase();
      const id = node.id.toLocaleLowerCase();
      let matchScore = Infinity;
      if (name === query) matchScore = 0;
      else if (wordPattern.test(name)) matchScore = 1;
      else if (title === query) matchScore = 2;
      else if (wordPattern.test(title)) matchScore = 3;
      else if (id === query) matchScore = 4;
      else if (wordPattern.test(id)) matchScore = 5;
      else if (name.includes(query)) matchScore = 6;
      else if (title.includes(query)) matchScore = 7;
      if (matchScore === Infinity) continue;
      const labelRank = SEARCH_LABEL_ORDER.indexOf(node.label);
      const score = matchScore * 100 + (labelRank < 0 ? 50 : labelRank);
      if (score < bestScore || (score === bestScore && node.name.length < this.nodes[index]?.name.length)) {
        index = candidate;
        bestScore = score;
      }
    }
    if (index < 0) {
      status.textContent = "No matching node was found in the exported graph.";
      return;
    }
    const node = this.nodes[index];
    if (this.preset === "clinical" && !CLINICAL_LABELS.has(node.label)) {
      this.preset = "all";
      document.querySelectorAll(".preset-button").forEach((button) => {
        button.classList.toggle("active", button.dataset.preset === "all");
      });
    }
    this.selectedLabels.add(node.label);
    document.querySelectorAll(".label-filter").forEach((checkbox) => {
      if (checkbox.value === node.label) checkbox.checked = true;
    });
    if (this.selectedSpecialty && node.specialty !== this.selectedSpecialty) {
      this.selectedSpecialty = "";
      document.getElementById("specialty-filter").value = "";
    }
    this.rebuild();
    this.selectNode(index);
    this.flyTo(index);
    status.textContent = `Focused: ${node.name || node.id}`;
  }

  flyTo(index) {
    const point = this.nodes[index].position;
    this.controls.target.copy(point);
    const distance = Math.max(24, this.camera.position.distanceTo(point) * 0.45);
    if (document.getElementById("camera-mode").checked) {
      this.camera.position.set(point.x, point.y, point.z + distance);
    } else {
      this.camera.position.set(point.x + distance * 0.35, point.y + distance * 0.25, point.z + distance);
    }
    this.camera.lookAt(point);
    this.controls.update();
  }

  selectNode(index) {
    this.focusIndex = index;
    this.rebuild();
    this.renderDetails(index);
  }

  renderDetails(index) {
    const node = this.nodes[index];
    const panel = document.getElementById("node-details");
    panel.className = "node-details";
    panel.replaceChildren();
    const kicker = document.createElement("div");
    kicker.className = "detail-kicker";
    kicker.textContent = node.label;
    const title = document.createElement("h2");
    title.className = "detail-name";
    title.textContent = node.name || node.id;
    panel.append(kicker, title);
    const fields = document.createElement("div");
    fields.className = "detail-fields";
    const addField = (label, value, href = null) => {
      if (value === null || value === undefined || value === "") return;
      const field = document.createElement("div");
      field.className = "detail-field";
      const caption = document.createElement("span");
      caption.textContent = label;
      const content = href ? document.createElement("a") : document.createElement("strong");
      content.textContent = String(value);
      if (href) {
        content.href = href;
        content.target = "_blank";
        content.rel = "noopener noreferrer";
      }
      field.append(caption, content);
      fields.append(field);
    };
    addField("Specialty", node.specialty);
    addField("Document title", node.documentTitle);
    addField("Page number", node.page);
    addField("Document ID", node.documentId);
    const source = safeOfficialUrl(node.sourceUrl);
    if (source) addField("Official ICMR source", node.sourceUrl, source);
    panel.append(fields);
    const neighborsTitle = document.createElement("div");
    neighborsTitle.className = "neighbor-title";
    neighborsTitle.textContent = `Connected neighbors (${this.adjacency[index].length})`;
    panel.append(neighborsTitle);
    const list = document.createElement("div");
    list.className = "neighbor-list";
    const neighbors = this.adjacency[index]
      .map(([neighbor, type]) => ({ neighbor, type }))
      .sort((a, b) => this.nodes[a.neighbor].name.localeCompare(this.nodes[b.neighbor].name))
      .slice(0, 40);
    if (!neighbors.length) {
      const empty = document.createElement("p");
      empty.className = "hint";
      empty.textContent = "No connected neighbors in this exported graph.";
      list.append(empty);
    }
    for (const item of neighbors) {
      const neighbor = this.nodes[item.neighbor];
      const button = document.createElement("button");
      button.type = "button";
      button.className = "neighbor-item";
      const name = document.createElement("strong");
      name.textContent = neighbor.name || neighbor.id;
      const relation = document.createElement("span");
      relation.textContent = this.data.relationship_types[item.type];
      const label = document.createElement("small");
      label.textContent = neighbor.label;
      button.append(name, relation, label);
      button.addEventListener("click", () => {
        this.selectNode(item.neighbor);
        this.flyTo(item.neighbor);
      });
      list.append(button);
    }
    panel.append(list);
  }

  reset() {
    this.preset = "all";
    this.selectedSpecialty = "";
    this.selectedLabels = new Set(this.data.labels);
    this.focusIndex = -1;
    document.querySelectorAll(".preset-button").forEach((button) => {
      button.classList.toggle("active", button.dataset.preset === "all");
    });
    document.querySelectorAll(".label-filter").forEach((checkbox) => { checkbox.checked = true; });
    document.getElementById("specialty-filter").value = "";
    document.getElementById("camera-mode").checked = false;
    this.controls.enableRotate = true;
    document.getElementById("edge-opacity").value = "18";
    document.getElementById("edge-opacity-value").value = "18%";
    this.lineMaterial.opacity = 0.18;
    document.getElementById("node-search").value = "";
    document.getElementById("search-status").textContent = "Search matches node names and source document titles.";
    this.controls.target.set(0, 0, 0);
    this.camera.position.set(0, 10, 260);
    this.rebuild();
    const details = document.getElementById("node-details");
    details.className = "node-details empty-state";
    details.innerHTML = '<div class="empty-icon">◇</div><strong>Select a graph node</strong><p>Click a point in the graph or search for a clinical concept to inspect its provenance and neighbors.</p>';
  }
}
