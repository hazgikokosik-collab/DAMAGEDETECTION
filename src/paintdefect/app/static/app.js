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

refreshStatus();
refreshHistory();
setInterval(refreshStatus, 3000);
setInterval(refreshLive, 300);
