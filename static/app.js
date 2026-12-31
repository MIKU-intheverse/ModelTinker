const $ = (id) => document.getElementById(id),
  pal = ["#2878c8", "#e8801a", "#2a9d5c", "#c2185b", "#7b52c4", "#8a6d3b", "#0f9fae", "#777"];
let cat,
  csv = null,
  names = ["x1", "x2"],
  hist = [];
const esc = (s) =>
  String(s).replace(
    /[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c],
  );
const opts = (el, list, v) => {
  el.innerHTML = list
    .map((o, i) => `<option value="${v ? i : esc(o)}">${esc(o)}</option>`)
    .join("");
};
function features(n) {
  names = n;
  opts($("x"), n, 1);
  opts($("y"), n, 1);
  $("y").value = 1;
}
function params() {
  const spec = cat[$("task").value].models[$("model").value];
  $("params").innerHTML = Object.entries(spec)
    .map(
      ([k, s]) =>
        `<label>${k.replaceAll("_", " ")}` +
        (s.type == "choice"
          ? `<select data-k="${k}">${s.options.map((o) => `<option>${o}</option>`).join("")}</select>`
          : `<input data-k="${k}" type="${s.type}" value="${s.default}" ${s.type == "number" ? `min="${s.min}" max="${s.max}" step="any"` : ""}>`) +
        "</label>",
    )
    .join("");
}
function task() {
  const c = cat[$("task").value];
  opts($("dataset"), c.datasets);
  opts($("model"), Object.keys(c.models));
  csv = null;
  $("file").value = "";
  params();
  peek();
  $("tune").disabled = $("task").value == "clustering";
  if ($("tune").disabled) $("tune").value = "";
}
async function go() {
  const body = { csv };
  ["task", "dataset", "model"].forEach((k) => (body[k] = $(k).value));
  ["x", "y", "noise", "test_size", "folds"].forEach((k) => (body[k] = +$(k).value));
  body.scale = $("scale").checked;
  body.all_features = $("all_features").checked;
  body.tune = $("tune").value || null;
  body.params = body.tune
    ? {}
    : Object.fromEntries(
        [...document.querySelectorAll("[data-k]")].map((e) => [e.dataset.k, e.value]),
      );
  $("go").disabled = true;
  $("go").textContent = "Running…";
  $("err").textContent = "";
  try {
    const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
      d = await res.json();
    if (!res.ok)
      throw Error(typeof d.detail == "string" ? d.detail : "Check the values you entered.");
    show(d, body);
  } catch (e) {
    $("err").textContent = e.message;
  }
  $("go").disabled = false;
  $("go").textContent = "Run experiment";
}
let last;
function show(d, b) {
  last = {
    code: d.code,
    title: `${b.model} on ${csv ? $("file").files[0].name : b.dataset}${b.tune ? " (tuned)" : ""}`,
  };
  $("actions").hidden = false;
  const fmt = (v) => (Number.isInteger(v) ? v : v.toFixed(3));
  $("metrics").innerHTML = Object.entries(d.metrics)
    .map(([k, v]) => `<div><b class="m">${fmt(v)}</b>${k}</div>`)
    .join("");
  const g = $("plot").getContext("2d"),
    xs = d.points.map((p) => p[0]),
    ys = d.points.map((p) => p[1]);
  const box = d.grid
    ? d.grid.box
    : [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const X = (v) => 12 + ((v - box[0]) / (box[1] - box[0] || 1)) * 616,
    Y = (v) => 468 - ((v - box[2]) / (box[3] - box[2] || 1)) * 456;
  const reg = b.task == "regression",
    lo = Math.min(...d.color),
    hi = Math.max(...d.color);
  const col = (c) =>
    reg
      ? `hsl(${230 - (230 * (c - lo)) / (hi - lo || 1)} 70% 52%)`
      : c < 0
        ? "#999"
        : pal[c % pal.length];
  g.clearRect(0, 0, 640, 480);
  if (d.grid) {
    const n = d.grid.n;
    g.globalAlpha = 0.22;
    d.grid.z.forEach((z, i) => {
      g.fillStyle = col(z);
      g.fillRect(
        12 + ((i % n) * 616) / n,
        468 - ((Math.floor(i / n) + 1) * 456) / n,
        616 / n + 1,
        456 / n + 1,
      );
    });
    g.globalAlpha = 1;
  }
  d.points.forEach((p, i) => {
    g.fillStyle = col(d.color[i]);
    g.beginPath();
    g.arc(X(p[0]), Y(p[1]), 4, 0, 7);
    g.fill();
  });
  $("caption").textContent =
    `${d.names[0]} (across) by ${d.names[1]} (up), colored by ${reg ? "target, blue low to red high" : b.task == "clustering" ? "cluster" : "class"}. ${d.seconds}s`;
  let h = "";
  if (d.confusion)
    h +=
      "<h3>Confusion matrix (rows actual, columns predicted)</h3><table>" +
      d.confusion.map((r) => "<tr>" + r.map((v) => `<td>${v}</td>`).join("") + "</tr>").join("") +
      "</table>";
  if (d.fit)
    h +=
      "<h3>Test predictions (first 15)</h3><table><tr><th>Actual<th>Predicted</tr>" +
      d.fit
        .slice(0, 15)
        .map((r) => `<tr><td>${r[0].toFixed(2)}<td>${r[1].toFixed(2)}`)
        .join("") +
      "</table>";
  if (d.tuning)
    h +=
      "<h3>Tuning results, best first</h3><table><tr><th>Settings<th>CV score</tr>" +
      d.tuning
        .map(
          (t) =>
            `<tr><td>${esc(JSON.stringify(t.params))}<td>${Number.isFinite(t.score) ? t.score.toFixed(3) + " ± " + t.std.toFixed(3) : "failed"}`,
        )
        .join("") +
      "</table>";
  $("extra").innerHTML = h;
  $("extra").hidden = !h;
  const [k, v] = Object.entries(d.metrics)[
    b.task == "clustering" && d.metrics.silhouette != null ? 2 : 0
  ];
  hist.unshift([
    hist.length + 1,
    csv ? "CSV" : b.dataset,
    b.model,
    b.tune ? JSON.stringify(d.tuning[0].params) : JSON.stringify(b.params),
    k,
    fmt(v),
  ]);
  table();
}
function download(text, filename, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = filename;
  a.click();
}
$("code").onclick = () => download(last.code, "experiment.py", "text/x-python");
// Keep a copy of the current result so the next run can be compared with it.
$("pin").onclick = () => {
  $("pinned-title").textContent = last.title;
  $("pinned-metrics").innerHTML = $("metrics").innerHTML;
  $("pinned-plot").src = $("plot").toDataURL();
  $("pinned").hidden = false;
};
$("unpin").onclick = () => ($("pinned").hidden = true);
const head = ["Run", "Data", "Model", "Settings", "Metric", "Score"];
function table() {
  $("history").innerHTML = [head, ...hist]
    .map((r) => "<tr>" + r.map((c) => `<td>${esc(c)}`).join(""))
    .join("");
}
$("export").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(
      [
        [head, ...hist]
          .map((r) => r.map((c) => `"${String(c).replaceAll('"', '""')}"`).join(","))
          .join("\n"),
      ],
      { type: "text/csv" },
    ),
  );
  a.download = "modeltinker-runs.csv";
  a.click();
};
$("file").onchange = async (e) => {
  const f = e.target.files[0];
  csv = f ? await f.text() : null;
  peek();
};
let seq = 0;
const table2 = (head, rows) =>
  "<table><tr>" +
  head.map((c) => `<th>${esc(c)}`).join("") +
  rows
    .map((r) => "<tr>" + r.map((c) => `<td>${c == null ? "<i>missing</i>" : esc(c)}`).join(""))
    .join("") +
  "</table>";
async function peek() {
  const id = ++seq,
    el = $("preview");
  el.textContent = "Loading…";
  try {
    const res = await fetch("/api/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task: $("task").value,
          dataset: $("dataset").value,
          noise: +$("noise").value,
          csv,
        }),
      }),
      d = await res.json();
    if (id != seq) return;
    if (!res.ok)
      throw Error(
        typeof d.detail == "string" ? d.detail : "The file is too large (limit is about 1 MB).",
      );
    features(d.features);
    const keys = ["column", "type", "missing", "unique", "min", "mean", "max"];
    el.innerHTML =
      `<p>${d.rows} rows, ${d.columns.length} columns, ${d.duplicates} duplicate rows.${d.target ? " Target: <b>" + esc(d.target) + "</b>." : ""}</p>` +
      d.warnings.map((w) => `<p style="color:var(--hot)">${esc(w)}</p>`).join("") +
      (d.classes
        ? "<h4>Rows per class</h4>" + table2(["Class", "Rows"], Object.entries(d.classes))
        : "") +
      "<h4>Columns</h4>" +
      table2(
        keys,
        d.stats.map((s) => keys.map((k) => s[k] ?? "–")),
      ) +
      `<h4>First ${d.head.length} rows</h4>` +
      table2(d.columns, d.head);
  } catch (e) {
    if (id == seq) {
      el.textContent = e.message;
      features([]);
    }
  }
}
$("noise").onchange = peek;
$("dataset").onchange = () => {
  csv = null;
  $("file").value = "";
  peek();
};
$("task").onchange = task;
$("model").onchange = params;
$("go").onclick = go;
fetch("/api/catalog")
  .then((r) => r.json())
  .then((c) => {
    cat = c;
    opts($("task"), Object.keys(c));
    task();
    table();
  });
