// Interfejs operatora - czysty JavaScript, bez budowania.
"use strict";

const $ = (id) => document.getElementById(id);
let cameraOk = false;
let busy = false;

const MODES = { zatrzymaj_i_ocen: "Zatrzymaj i oceń", wgrane_zdjecie: "Wgrane zdjęcie" };

function setBanner(text, isError) {
  const b = $("banner");
  if (!text) { b.classList.add("hidden"); return; }
  b.textContent = text;
  b.classList.toggle("error", !!isError);
  b.classList.remove("hidden");
}

function setBusy(on) {
  busy = on;
  $("busy").classList.toggle("hidden", !on);
  $("btn-freeze").disabled = on || !cameraOk;
  $("btn-upload").disabled = on;
}

function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString("pl-PL");
}

async function refreshStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    $("threshold").textContent = Number(s.prog).toFixed(2);
    $("model-name").textContent = s.model ? (s.model.plik + (s.model.wersja ? " (" + s.model.wersja + ")" : "")) : "BRAK";
    $("camera-desc").textContent = s.kamera.opis + (s.kamera.dostepna ? "" : " – niedostępna");
    const wasOk = cameraOk;
    cameraOk = !s.tylko_wgrywanie;
    $("btn-freeze").disabled = busy || !cameraOk;
    $("live-off").classList.toggle("hidden", cameraOk);
    $("live").classList.toggle("hidden", !cameraOk);
    if (cameraOk && !wasOk) { $("live").src = "/stream.mjpg?t=" + Date.now(); }
    setBanner(s.komunikat, !s.model);
  } catch (e) {
    setBanner("Brak połączenia z aplikacją na Jetsonie.", true);
  }
}

async function refreshLive() {
  if (!cameraOk) { setIndicator(null); return; }
  try {
    const r = await fetch("/api/live");
    const l = await r.json();
    $("live-fps").textContent = (l.fps || 0).toFixed(1) + " FPS";
    if (l.stan === "podglad") setIndicator(l.wada, l.liczba);
    else if (l.stan === "ocena_w_toku") setIndicator(null, 0, "ocena…");
    else if (l.stan === "brak_modelu") setIndicator(null, 0, "brak modelu");
    else setIndicator(null, 0, l.stan);
  } catch (e) { /* kolejna próba za chwilę */ }
}

function setIndicator(defect, n, text) {
  const el = $("live-indicator");
  el.className = "indicator " + (defect === true ? "defect" : defect === false ? "ok" : "neutral");
  el.textContent = text || (defect === true ? "WADA (" + n + ")" : defect === false ? "brak wady" : "–");
}

function showResult(d) {
  const isDefect = d.decyzja === "wada";
  const dec = $("decision");
  dec.className = "decision " + (isDefect ? "defect" : "ok");
  dec.textContent = isDefect ? "WADA (" + d.liczba_wad + ")" : "BRAK WADY";
  $("result-meta").innerHTML = "";
  const meta = [
    ["ID części", d.id_czesci || "–"], ["Tryb", MODES[d.tryb] || d.tryb], ["Czas", fmtTime(d.czas)],
    ["Próg", Number(d.prog).toFixed(2)], ["Czas oceny", (d.czas_oceny_ms || 0) + " ms"],
  ];
  meta.forEach(([k, v]) => {
    const s = document.createElement("span");
    s.innerHTML = k + ": <b></b> &nbsp; ";
    s.querySelector("b").textContent = v;
    $("result-meta").appendChild(s);
  });
  const img = $("result-img");
  img.src = d.url.ramki + "?t=" + Date.now();
  img.classList.remove("hidden");
  $("result-link").href = d.url.ramki;
  const tb = $("box-list");
  tb.innerHTML = "";
  (d.wykrycia || []).forEach((b, i) => {
    const tr = document.createElement("tr");
    [String(i + 1), Number(b.conf).toFixed(3),
     [b.x1, b.y1, b.x2, b.y2].map((v) => Math.round(v)).join(", ")].forEach((t) => {
      const td = document.createElement("td"); td.textContent = t; tr.appendChild(td);
    });
    tb.appendChild(tr);
  });
  if (!(d.wykrycia || []).length) {
    tb.innerHTML = "<tr><td colspan='3'>Nie wykryto wad.</td></tr>";
  }
}

async function refreshHistory() {
  try {
    const r = await fetch("/api/results?limit=15");
    const rows = await r.json();
    const tb = $("history");
    tb.innerHTML = "";
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      tr.className = "clickable";
      const cells = [fmtTime(row.czas), row.id_czesci || "–", MODES[row.tryb] || row.tryb,
        row.decyzja === "wada" ? "WADA" : "brak wady", row.liczba_wad];
      cells.forEach((t, i) => {
        const td = document.createElement("td"); td.textContent = t;
        if (i === 3) td.className = row.decyzja; tr.appendChild(td);
      });
      const td = document.createElement("td");
      const a = document.createElement("a");
      a.href = row.url.ramki; a.target = "_blank"; a.textContent = "obraz";
      td.appendChild(a); tr.appendChild(td);
      tr.addEventListener("click", async (ev) => {
        if (ev.target.tagName === "A") return;
        const res = await fetch("/api/results/" + encodeURIComponent(row.id));
        if (res.ok) showResult(await res.json());
      });
      tb.appendChild(tr);
    });
  } catch (e) { /* ignorujemy */ }
}

async function post(url, body) {
  setBusy(true);
  try {
    const r = await fetch(url, { method: "POST", body });
    const d = await r.json();
    if (!r.ok) { setBanner(d.detail || "Błąd oceny.", true); return; }
    showResult(d);
    refreshHistory();
  } catch (e) {
    setBanner("Błąd połączenia podczas oceny.", true);
  } finally {
    setBusy(false);
  }
}

$("eval-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  if (busy || !cameraOk) return;
  const fd = new FormData();
  fd.append("part_id", $("part-id").value.trim());
  post("/api/freeze", fd);
});

$("upload-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  if (busy) return;
  const f = $("file").files[0];
  if (!f) { setBanner("Wybierz plik ze zdjęciem.", true); return; }
  const fd = new FormData();
  fd.append("file", f);
  fd.append("part_id", $("part-id").value.trim());
  post("/api/upload", fd);
});

// ------------------------------------------------------------------------------------- Test folderu
// Przeglądarka wysyła zdjęcia z wybranego folderu po kolei do /api/test/image (Ocena testowa, bez zapisu),
// mierzy czas każdego żądania, a na końcu /api/test/score porównuje wyniki z etykietami YOLO.
const IMG_RE = /\.(jpe?g|png|bmp|tiff?|webp)$/i;
const SPLIT_ALIAS = { train: "train", valid: "valid", val: "valid", test: "test" };
const ERR_TEXT = { pominieta_wada: "POMINIĘTA WADA", falszywy_alarm: "FAŁSZYWY ALARM",
  niepelne_trafienie: "część wad bez ramki" };
let testSet = null;
let testStop = false;
let testResults = null;
let testItems = [];  // ocenione zdjęcia: {file, path, result, wynik, error} - do podglądu

const relPath = (f) => f.webkitRelativePath || f.name;

function splitOf(path) {
  const parts = path.split("/");
  const i = parts.lastIndexOf("images");
  return i > 0 ? (SPLIT_ALIAS[parts[i - 1].toLowerCase()] || "") : "";
}

function labelPathFor(path) {
  // .../images/x.jpg -> .../labels/x.txt (Roboflow, Ultralytics); inaczej x.txt obok zdjęcia (CVAT YOLO 1.1)
  const parts = path.split("/");
  const i = parts.lastIndexOf("images");
  if (i >= 0) parts[i] = "labels";
  return parts.join("/").replace(/\.[^./]+$/, ".txt");
}

function scanTestFolder(files) {
  const all = Array.from(files).filter((f) => !relPath(f).includes("__MACOSX"));
  const byPath = new Map(all.map((f) => [relPath(f), f]));
  const namesFile = all.filter((f) => /^(data\.ya?ml|dataset\.yaml|obj\.names)$/i.test(f.name))
    .sort((a, b) => relPath(a).split("/").length - relPath(b).split("/").length)[0] || null;
  const images = all.filter((f) => IMG_RE.test(f.name)).map((f) => {
    const p = relPath(f);
    return { path: p, file: f, split: splitOf(p), label: byPath.get(labelPathFor(p)) || null };
  }).sort((a, b) => a.path.localeCompare(b.path));
  return { images, namesFile, hasLabels: !!namesFile || images.some((im) => im.label) };
}

function selectedTestImages() {
  const split = $("test-split").classList.contains("hidden") ? "" : $("test-split").value;
  return testSet ? testSet.images.filter((im) => !split || im.split === split) : [];
}

function updateTestInfo() {
  const imgs = selectedTestImages();
  const withLabels = testSet && testSet.hasLabels;
  $("test-info").textContent = imgs.length
    ? imgs.length + " zdjęć " + (withLabels ? "z etykietami - zostanie policzony czas i trafność."
      : "bez etykiet - zostanie zmierzony tylko czas reakcji.")
    : "W wybranym folderze nie ma zdjęć (JPG, PNG, BMP, TIFF, WEBP).";
  $("btn-test-start").disabled = !imgs.length;
}

$("test-dir").addEventListener("change", () => {
  testSet = scanTestFolder($("test-dir").files);
  const splits = [...new Set(testSet.images.map((im) => im.split).filter(Boolean))];
  const sel = $("test-split");
  sel.innerHTML = "";
  if (splits.length) {
    splits.concat([""]).forEach((s) => {
      const o = document.createElement("option");
      o.value = s;
      o.textContent = s ? s + " (" + testSet.images.filter((im) => im.split === s).length + ")" : "wszystkie";
      sel.appendChild(o);
    });
    sel.value = splits.includes("test") ? "test" : splits[0];
  }
  sel.classList.toggle("hidden", !splits.length);
  $("test-split-label").classList.toggle("hidden", !splits.length);
  updateTestInfo();
});
$("test-split").addEventListener("change", updateTestInfo);

function testCell(tr, idx, text, cls) {
  const td = tr.children[idx];
  td.textContent = text;
  if (cls) td.className = cls;
}

async function runFolderTest() {
  const imgs = selectedTestImages();
  if (!imgs.length) return;
  testStop = false;
  testResults = null;
  ["btn-test-start", "test-dir", "test-split"].forEach((id) => { $(id).disabled = true; });
  $("btn-test-stop").classList.remove("hidden");
  $("btn-test-csv").classList.add("hidden");
  $("test-summary").classList.add("hidden");
  $("test-table").classList.remove("hidden");
  const prog = $("test-progress");
  prog.classList.remove("hidden");
  prog.max = imgs.length;
  prog.value = 0;
  const tb = $("test-rows");
  tb.innerHTML = "";
  const entries = [];
  const rows = [];
  const entryItems = [];
  testItems = [];
  for (let i = 0; i < imgs.length && !testStop; i++) {
    const im = imgs[i];
    const item = { file: im.file, path: im.path, result: null, wynik: null, error: null };
    const idx = testItems.push(item) - 1;
    const tr = document.createElement("tr");
    for (let k = 0; k < 9; k++) tr.appendChild(document.createElement("td"));
    tr.addEventListener("click", () => openViewer(idx));
    tr.children[8].innerHTML = "<a>podgląd</a>";
    testCell(tr, 0, String(i + 1));
    testCell(tr, 1, im.file.name);
    tr.children[1].title = im.path;
    testCell(tr, 7, "ocena…");
    tb.appendChild(tr);
    const fd = new FormData();
    fd.append("file", im.file, im.file.name);
    const t0 = performance.now();
    let r = null;
    let d = null;
    try {
      r = await fetch("/api/test/image", { method: "POST", body: fd });
      d = await r.json();
    } catch (e) {
      testCell(tr, 7, "błąd połączenia", "err");
      item.error = "błąd połączenia";
      continue;
    }
    const secs = (performance.now() - t0) / 1000;
    testCell(tr, 2, secs.toFixed(2));
    if (!r.ok) {
      item.error = "odrzucone: " + (d.detail || r.status);
      testCell(tr, 7, item.error, "err");
    } else {
      item.result = d;
      testCell(tr, 3, d.decyzja === "wada" ? "WADA" : "brak wady", d.decyzja);
      testCell(tr, 4, String(d.liczba_wad));
      testCell(tr, 7, testSet.hasLabels ? "" : "–");
      entries.push({ name: im.path, result: d, czas_s: secs,
        labels: testSet.hasLabels ? (im.label ? await im.label.text() : "") : null });
      rows.push(tr);
      entryItems.push(item);
    }
    prog.value = i + 1;
    $("test-info").textContent = "Oceniono " + (i + 1) + " z " + imgs.length + (testStop ? " - zatrzymano." : "…");
  }
  await scoreFolderTest(entries, rows, entryItems);
  ["btn-test-start", "test-dir", "test-split"].forEach((id) => { $(id).disabled = false; });
  $("btn-test-stop").classList.add("hidden");
}

async function scoreFolderTest(entries, rows, entryItems) {
  if (!entries.length) { $("test-info").textContent = "Żadne zdjęcie nie zostało ocenione."; return; }
  const body = { entries, names_file: "", names_text: "" };
  if (testSet.namesFile) {
    body.names_file = testSet.namesFile.name;
    body.names_text = await testSet.namesFile.text();
  }
  try {
    const r = await fetch("/api/test/score", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) });
    const d = await r.json();
    if (!r.ok) { setBanner(d.detail || "Błąd podsumowania testu.", true); return; }
    testResults = d.wyniki.map((w, i) => {
      const row = Object.assign({ sciezka: entries[i].name }, w);
      delete row.etykiety;  // ramki do podglądu - nie do CSV
      delete row.wykrycia_trafne;
      return row;
    });
    d.wyniki.forEach((w, i) => {
      entryItems[i].wynik = w;
      if (w.wady_w_etykiecie === null) return;
      testCell(rows[i], 5, String(w.wady_w_etykiecie));
      testCell(rows[i], 6, String(w.trafione));
      testCell(rows[i], 7, ERR_TEXT[w.blad] || "OK",
        w.blad === "niepelne_trafienie" ? "warn" : (w.blad ? "err" : "okc"));
    });
    $("test-summary").textContent = d.podsumowanie;
    $("test-summary").classList.remove("hidden");
    $("btn-test-csv").classList.remove("hidden");
    $("test-info").textContent = "Test zakończony: " + entries.length + " zdjęć.";
  } catch (e) {
    setBanner("Błąd połączenia podczas podsumowania testu.", true);
  }
}

function downloadTestCsv() {
  if (!testResults || !testResults.length) return;
  const cols = Object.keys(testResults[0]);
  const esc = (v) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",;\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  const csv = [cols.join(",")].concat(testResults.map((r) => cols.map((c) => esc(r[c])).join(","))).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "test_folderu_" + new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-") + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// ------------------------------------------------------------------- podgląd zdjęcia z Testu folderu
// Zdjęcie rysowane w przeglądarce z wybranego pliku + ramki z odpowiedzi aplikacji (nic nie jest zapisywane).
let viewerIdx = -1;
let viewerBitmap = null;

async function openViewer(i) {
  if (i < 0 || i >= testItems.length) return;
  viewerIdx = i;
  const it = testItems[i];
  $("viewer").classList.remove("hidden");
  $("viewer-title").textContent = (i + 1) + "/" + testItems.length + "  " + it.file.name;
  const w = it.wynik;
  const parts = [];
  if (it.result) {
    parts.push(it.result.decyzja === "wada" ? "WADA" : "brak wady");
    parts.push("ramki: " + it.result.liczba_wad);
  }
  if (w && w.wady_w_etykiecie !== null) {
    parts.push("wady w etykiecie: " + w.wady_w_etykiecie + ", trafione: " + w.trafione);
    parts.push(ERR_TEXT[w.blad] || "OK");
  }
  if (it.error) parts.push(it.error);
  $("viewer-meta").textContent = parts.join(" | ");
  $("viewer-prev").disabled = i === 0;
  $("viewer-next").disabled = i === testItems.length - 1;
  if (viewerBitmap) viewerBitmap.close();
  viewerBitmap = null;
  try {
    viewerBitmap = await createImageBitmap(it.file, { imageOrientation: "from-image" });
  } catch (e) { viewerBitmap = null; }
  if (viewerIdx === i) drawViewer();
}

function drawViewer() {
  if (viewerIdx < 0) return;
  const it = testItems[viewerIdx];
  const c = $("viewer-canvas");
  const ctx = c.getContext("2d");
  if (!viewerBitmap) {
    c.width = 640; c.height = 80;
    ctx.fillStyle = "#98a2ad"; ctx.font = "18px sans-serif";
    ctx.fillText("Przeglądarka nie potrafi wyświetlić tego pliku.", 20, 45);
    return;
  }
  c.width = viewerBitmap.width;
  c.height = viewerBitmap.height;
  ctx.drawImage(viewerBitmap, 0, 0);
  const r = it.result;
  if (!r) return;
  const sx = c.width / r.obraz.szerokosc;
  const sy = c.height / r.obraz.wysokosc;
  const lw = Math.max(2, Math.round(Math.max(c.width, c.height) / 450));
  ctx.font = "bold " + (lw * 7) + "px sans-serif";
  ctx.textBaseline = "bottom";
  // napisy: ramki modelu nad ramką, wady z etykiety pod ramką - żeby się nie zasłaniały
  const box = (b, color, dashed, text, below) => {
    const x = b.x1 * sx, y = b.y1 * sy, w = (b.x2 - b.x1) * sx, h = (b.y2 - b.y1) * sy;
    ctx.setLineDash(dashed ? [lw * 4, lw * 3] : []);
    ctx.lineWidth = dashed && color === "#ffcc00" ? lw * 1.6 : lw;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, w, h);
    if (text) {
      ctx.setLineDash([]);
      const tw = ctx.measureText(text).width + lw * 2;
      const fitsAbove = y > lw * 9;
      const fitsBelow = y + h + lw * 9 <= c.height;
      const ty = below ? (fitsBelow ? y + h + lw * 8 : y + h) : (fitsAbove ? y : y + h + lw * 9);
      ctx.fillStyle = color;
      ctx.fillRect(x, ty - lw * 8, tw, lw * 8);
      ctx.fillStyle = "#000";
      ctx.fillText(text, x + lw, ty - lw * 0.5);
    }
  };
  const w = it.wynik;
  if ($("viewer-show-gt").checked && w && w.etykiety) {
    w.etykiety.forEach((g) => box(g, g.trafiona ? "#34c759" : "#ffcc00", true, g.trafiona ? "" : "POMINIĘTA", true));
  }
  if ($("viewer-show-pred").checked) {
    r.wykrycia.forEach((d, k) => {
      const ok = !w || !w.wykrycia_trafne || w.wykrycia_trafne[k];
      box(d, ok ? "#ff3b30" : "#d24bff", false, Number(d.conf).toFixed(2));
    });
  }
  // decyzja w rogu - jak na obrazie z ramkami w Ocenie
  const label = r.decyzja === "wada" ? "WADA" : "BRAK WADY";
  ctx.setLineDash([]);
  ctx.font = "bold " + (lw * 10) + "px sans-serif";
  const tw = ctx.measureText(label).width + lw * 6;
  ctx.fillStyle = r.decyzja === "wada" ? "#e5484d" : "#3fa65a";
  ctx.fillRect(0, 0, tw, lw * 14);
  ctx.fillStyle = "#fff";
  ctx.fillText(label, lw * 3, lw * 12);
}

function closeViewer() {
  $("viewer").classList.add("hidden");
  viewerIdx = -1;
}

function saveViewerImage() {
  if (viewerIdx < 0) return;
  const name = testItems[viewerIdx].file.name.replace(/\.[^.]+$/, "") + "_ramki.jpg";
  $("viewer-canvas").toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }, "image/jpeg", 0.92);
}

$("viewer-prev").addEventListener("click", () => openViewer(viewerIdx - 1));
$("viewer-next").addEventListener("click", () => openViewer(viewerIdx + 1));
$("viewer-close").addEventListener("click", closeViewer);
$("viewer-save").addEventListener("click", saveViewerImage);
$("viewer-show-pred").addEventListener("change", drawViewer);
$("viewer-show-gt").addEventListener("change", drawViewer);
$("viewer").addEventListener("click", (ev) => { if (ev.target === $("viewer")) closeViewer(); });
document.addEventListener("keydown", (ev) => {
  if (viewerIdx < 0) return;
  if (ev.key === "Escape") closeViewer();
  else if (ev.key === "ArrowLeft") openViewer(viewerIdx - 1);
  else if (ev.key === "ArrowRight") openViewer(viewerIdx + 1);
});

$("btn-test-start").addEventListener("click", runFolderTest);
$("btn-test-stop").addEventListener("click", () => { testStop = true; });
$("btn-test-csv").addEventListener("click", downloadTestCsv);

refreshStatus();
refreshHistory();
setInterval(refreshStatus, 3000);
setInterval(refreshLive, 300);
