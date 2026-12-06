"use strict";

const byId = id => document.getElementById(id);
const score = value => Number.isFinite(value) ? value.toFixed(2) : "—";
const names = {
  "contact-mlp": "MLP по контактам",
  "graph-convolution": "Графовая сеть",
  "gated-graph": "Графовая сеть со смешиванием",
  "gated-recent": "Графовая сеть с нуля",
  "gated-future": "Графовая сеть · приоритет связей"
};
let snapshot;
let decisionSent = false;

function size(bytes) {
  const mb = bytes / 1024 ** 2;
  return mb >= 1024 ? `${(mb / 1024).toFixed(2)} ГиБ` : `${Math.round(mb)} МиБ`;
}

function draw(records, maxEpochs) {
  const canvas = byId("chart");
  const metric = byId("metric").value;
  const rows = records.filter(row => Number.isFinite(row[metric]));
  const ratio = window.devicePixelRatio || 1;
  const {width, height} = canvas.getBoundingClientRect();
  if (width < 1 || height < 1) return;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const plot = { left: 41, right: width - 15, top: 13, bottom: height - 30 };
  const values = rows.map(row => row[metric]);
  const high = values.length ? Math.max(...values) : 1;
  const low = values.length ? Math.min(...values) : 0;
  const step = Math.max((high - low) / 4, high * 0.015, 0.0001);
  const floor = Math.max(0, low - step * 0.7);
  const ceiling = Math.max(high + step * 0.7, floor + step * 2);
  const limit = Math.max(maxEpochs || 12, 2);
  const x = epoch => plot.left + (epoch - 1) / (limit - 1) * (plot.right - plot.left);
  const y = value => plot.bottom - (value - floor) / (ceiling - floor) * (plot.bottom - plot.top);
  ctx.font = "10px monospace";
  ctx.fillStyle = "#a8b6ad";
  ctx.strokeStyle = "#31403d";
  for (let i = 0; i <= 4; i++) {
    const level = floor + (ceiling - floor) * i / 4;
    const at = y(level);
    ctx.beginPath();
    ctx.moveTo(plot.left, at);
    ctx.lineTo(plot.right, at);
    ctx.stroke();
    if (rows.length) ctx.fillText(level.toFixed(step < 0.01 ? 3 : 2), 2, at + 4);
    const epoch = 1 + Math.round((limit - 1) * i / 4);
    if (limit >= 5) ctx.fillText(String(epoch), x(epoch) - 4, height - 8);
  }
  byId("chart-empty").hidden = rows.length > 0;
  if (!rows.length) return;
  ctx.strokeStyle = "#d1ef9b";
  ctx.fillStyle = "#d1ef9b";
  ctx.lineWidth = 2;
  ctx.beginPath();
  rows.forEach((row, index) => {
    if (index === 0) ctx.moveTo(x(row.epoch), y(row[metric]));
    else ctx.lineTo(x(row.epoch), y(row[metric]));
  });
  ctx.stroke();
  const last = rows.at(-1);
  ctx.beginPath();
  ctx.arc(x(last.epoch), y(last[metric]), 3.5, 0, Math.PI * 2);
  ctx.fill();
}

function render(data) {
  const {state, historical, active, recipes, downloads, final, local, ready: readyRun} = data;
  const ready = downloads.filter(day => day.phase === "ready").length;
  const transfer = downloads.find(day => day.phase === "downloading");
  const historyReady = historical.phase === "history-ready";
  let phase = "Подготовка исторических данных";
  let detail = "Используем подготовленные окна дней 02–16 с KINGSTON.";
  let stage = 0;
  if (historical.phase === "history-training") {
    phase = "Историческое предобучение";
    detail = `Эпоха ${historical.history.length} / ${historical.epochs} · дни 02–16`;
  }
  if (historyReady) {
    stage = 1;
    phase = "Подготовка новых данных";
    detail = ready < downloads.length ? `Архивов готово ${ready} из ${downloads.length}` : "Архивы готовы. Строятся окна и эталоны.";
  }
  if (state.phase === "training" || state.phase === "next") {
    stage = 2;
    phase = active.phase === "scoring" ? "Оценка на dev" : "Обучение кандидата";
    detail = names[state.candidate] || "Подготавливаем модель";
  }
  if (state.phase === "decision") {
    stage = 2;
    phase = "Выбор модели";
    detail = "Лидер по дням 87–89 готов к фиксации.";
  }
  if (state.phase === "holdout" || state.phase === "complete") {
    stage = 3;
    phase = state.phase === "complete" ? "Оценка завершена" : "Закрытый тест";
    detail = `День 90 · ${names[state.accepted?.name] || "зафиксированная модель"}`;
  }
  if (state.phase === "paused-downloads") {
    phase = "Загрузка остановлена";
    detail = "Текущие модели используют архивы, которые уже есть на диске.";
  } else if (data.logs.at(-1)?.match(/Error:|ошибка|failed/i)) {
    detail = "Откройте журнал для подробностей сбоя.";
  }
  byId("phase").textContent = phase;
  byId("phase-detail").textContent = detail;
  Array.from(byId("flow").children).forEach((step, index) => {
    step.classList.toggle("current", index === stage);
    if (index === stage) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
  });
  byId("best-score").textContent = score(state.best?.score);
  byId("best-name").textContent = names[state.best?.name] || "Оценка на днях 87–89";
  byId("final-score").textContent = score(final.score);
  byId("final-note").textContent = final.score == null ? `Цель ≥ ${data.target}`
    : final.reached ? `Цель ≥ ${data.target} достигнута` : `Ниже цели ${data.target}`;

  const localRunning = ["training", "scoring", "between", "tuning-training", "sweep-training", "neural-training", "merge-training"].includes(local?.phase);
  let chart = historical;
  if (active.history?.length) chart = active;
  if (local?.progress && (localRunning || chart === historical)) chart = local.progress;
  if (readyRun?.phase === "training" && readyRun.progress?.history?.length) chart = readyRun.progress;
  if (active.history?.length && state.phase === "training") chart = active;
  const completed = chart.history?.at(-1)?.epoch || 0;
  let chartName = "Предобучение";
  if (chart === active) chartName = names[state.candidate] || "Кандидат";
  if (chart === local?.progress) chartName = "Подбор на готовых данных";
  if (chart === readyRun?.progress) chartName = readyRun.candidate;
  byId("chart-note").textContent = `${chartName} · ${completed} / ${chart.epochs || 12} эпох`;
  draw(chart.history || [], chart.epochs);
  renderLocal(local);
  renderReady(readyRun);

  byId("data-note").textContent = "Новые дни 70–89 · KINGSTON";
  byId("archive-count").textContent = `${ready} / ${downloads.length}`;
  byId("days").replaceChildren(...downloads.map(day => {
    const node = document.createElement("span");
    node.className = `day ${day.phase}`;
    node.textContent = day.day;
    node.title = day.bytes ? `День ${day.day} · ${size(day.bytes)}` : `День ${day.day} · Ожидает`;
    return node;
  }));
  byId("download-note").textContent = data.downloads_paused ? "Загрузка новых архивов остановлена."
    : transfer ? `День ${transfer.day} · ${size(transfer.bytes)} загружено`
    : ready === downloads.length ? "Все архивы готовы." : "Загрузка ожидает следующий архив.";

  const results = new Map((state.results || []).map(row => [row.name, row]));
  byId("results").replaceChildren(...recipes.map(recipe => {
    const row = document.createElement("tr");
    const result = results.get(recipe.name);
    const isCurrent = recipe.name === state.candidate && state.phase === "training";
    row.classList.toggle("leader", recipe.name === state.best?.name);
    for (const value of [names[recipe.name] || recipe.name,
        recipe.history ? "Предобучение" : "—", recipe.epochs, score(result?.score),
        result ? "Оценён" : isCurrent ? "В работе" : "В очереди"]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
  const breakdown = final.report?.tasks
    ? Object.entries(final.report.tasks) : Object.entries(state.best?.by_window || {}).map(([day, row]) => [`День ${day.slice(-2)}`, row.score]);
  byId("scores").replaceChildren(...breakdown.map(([label, value]) => {
    const node = document.createElement("span");
    node.textContent = `${label} · ${score(value)}`;
    return node;
  }));
  const accept = byId("accept");
  accept.hidden = state.phase !== "decision" || results.size !== recipes.length;
  accept.disabled = decisionSent || data.decision_pending;
  const logs = byId("logs");
  logs.textContent = data.logs.join("\n") || "Ожидание данных";
  logs.scrollTop = logs.scrollHeight;
}

function renderLocal(local) {
  byId("local").hidden = !local?.phase;
  if (!local?.phase) return;
  byId("local-score").textContent = score(local.best?.score);
  const candidate = local.recipes.find(recipe => recipe.name === local.candidate);
  const messages = {
    training: `${candidate?.label || "Обучение"} · эпоха ${local.progress?.history?.length || 0} / ${candidate?.epochs || "—"}`,
    scoring: `${candidate?.label || "Кандидат"} · считаю Score по трём дням`,
    between: "Перехожу к следующему кандидату",
    "tuning-preparing": "Готовлю признаки истории из дней 03–13",
    "tuning-screening": `${candidate?.label || "Калибровка GCN"} · отбор на дне 14`,
    "tuning-training": `${candidate?.label || "Дообучение GCN"} · эпоха ${local.progress?.history?.length || 0} / ${candidate?.epochs || "—"}`,
    "tuning-scoring": `${candidate?.label || "Калибровка GCN"} · проверка на днях 14–16`,
    "tuning-error": local.error || "Сбой калибровки GCN",
    "sweep-preparing": "Серия 85+ · строю признаки активности и контактов",
    "sweep-training": `Серия 85+ · дообучение GCN · эпоха ${local.progress?.history?.length || 0} / 24`,
    "sweep-scoring": `${candidate?.label || "Серия 85+"} · проверка на днях 14–16`,
    "sweep-error": local.error || "Сбой серии 85+",
    "neural-queued": "Нейронный поиск соседей · в очереди",
    "neural-training": `${candidate?.label || "Нейрососеди"} · эпоха ${local.progress?.history?.length || 0} / ${candidate?.epochs || "—"}`,
    "neural-scoring": `${candidate?.label || "Нейрососеди"} · оценка на днях 14–16`,
    "neural-error": local.error || "Сбой нейронного подбора",
    "forecast-queued": "Прямой прогноз новых контактов · в очереди",
    "forecast-training": "Обучаю прямой прогноз новых контактов на днях 03–13",
    "forecast-diagnostic": "Измеряю MRR прямого прогноза",
    "forecast-scoring": `${candidate?.label || "Прямой прогноз"} · проверяю эмбеддинг на днях 14–16`,
    "forecast-error": local.error || "Сбой прямого прогноза",
    "merge-queued": "Объединение прогноза с эмбеддингом · в очереди",
    "merge-preparing": "Готовлю исходные контакты для объединения",
    "merge-training": `${candidate?.label || "Объединение"} · эпоха ${local.progress?.history?.length || 0} / ${candidate?.epochs || "—"}`,
    "merge-scoring": `${candidate?.label || "Объединение"} · оценка на днях 14–16`,
    "merge-error": local.error || "Сбой объединения",
    complete: "Подбор завершён",
    error: local.error || "Сбой локального подбора"
  };
  byId("local-phase").textContent = messages[local.phase] || "Подготовка";
  const direct = Object.entries(local.direct_forecast || {});
  byId("direct-forecast").hidden = !direct.length;
  byId("direct-forecast").textContent = direct.length
    ? `MRR прямого прогноза · ${direct.map(([day, value]) => `день ${day.slice(-2)} · ${value.toFixed(3)}`).join(" / ")}` : "";
  const hybrid = local.hybrid;
  const selectedHybrid = hybrid?.summaries?.[hybrid.selected];
  byId("hybrid-mrr").hidden = !hybrid?.phase;
  if (hybrid?.phase) {
    const labels = selectedHybrid ? [`MRR гибрида · среднее ${selectedHybrid.mrr.toFixed(3)}`,
      `Минимум ${selectedHybrid.min_mrr.toFixed(3)} · цель ≥ ${hybrid.target.toFixed(2)}`,
      ...Object.entries(hybrid.by_day).map(([day, methods]) =>
        `День ${day.slice(-2)} · ${methods[hybrid.selected].mrr.toFixed(3)}`)] : ["Оценка MRR гибрида"];
    byId("hybrid-mrr").replaceChildren(...labels.map(label => {
      const node = document.createElement("span");
      node.textContent = label;
      return node;
    }));
  }
  const sweep = local.sweep;
  byId("sweep-progress").hidden = !sweep;
  if (sweep) {
    const suffix = sweep.phase === "queued" ? " · в очереди"
      : sweep.phase === "target" ? " · цель достигнута"
        : sweep.phase === "complete" ? " · серия завершена" : "";
    const failures = sweep.failed ? ` · ошибок ${sweep.failed}` : "";
    byId("sweep-note").textContent = `Цель ≥ ${sweep.target} · оценено ${sweep.evaluated} из ${sweep.total}${failures}${suffix}`;
    byId("sweep-meter").max = sweep.total;
    byId("sweep-meter").value = sweep.evaluated;
  }
  const results = new Map((local.results || []).map(row => [row.name, row]));
  byId("local-results").replaceChildren(...local.recipes.map(recipe => {
    const row = document.createElement("tr");
    const result = results.get(recipe.name);
    row.classList.toggle("leader", recipe.name === local.best?.name);
    const ranks = Object.values(result?.by_day || result?.by_window || {})
      .map(day => day.metrics?.partner_new_mrr).filter(Number.isFinite);
    const meanMrr = ranks.length ? (ranks.reduce((sum, rank) => sum + rank, 0) / ranks.length).toFixed(3) : "—";
    const values = [recipe.label, recipe.epochs ?? "—",
        ...local.dev_days.map(day => score(result?.by_day?.[`test_day${day}`]?.score
          ?? (day === 14 ? local.screened?.[recipe.name] : undefined))), meanMrr, score(result?.score)];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
}

function renderReady(run) {
  byId("ready").hidden = !run?.phase;
  if (!run?.phase) return;
  byId("ready-split").textContent = `Источник ${run.source} · обучение ${run.fit.join(", ")} · оценка ${run.dev}`;
  byId("ready-score").textContent = score(run.best?.score);
  const phases = {
    preparing: "Извлекаю окна из готовых архивов",
    queued: "Окна готовы · обучение в очереди",
    building: "Строю срезы и эталон оценки",
    training: `${run.candidate} · эпоха ${run.epoch} / ${run.epochs}`,
    scoring: `${run.candidate} · считаю Score`,
    complete: "Подбор завершён",
    error: run.error || "Сбой подбора"
  };
  byId("ready-phase").textContent = `${phases[run.phase] || run.phase} · оценено ${run.results.length} из ${run.total}`;
  byId("ready-results").replaceChildren(...run.results.map(result => {
    const node = document.createElement("span");
    node.textContent = `${result.label} · ${score(result.score)}`;
    return node;
  }));
}

async function refresh() {
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    if (!response.ok) throw new Error("status");
    snapshot = await response.json();
    render(snapshot);
    byId("connection").lastChild.textContent = " Локальный прогон";
    byId("connection").className = "live";
  } catch {
    byId("connection").lastChild.textContent = " Переподключение";
    byId("connection").className = "offline";
  } finally {
    window.setTimeout(refresh, 3000);
  }
}

byId("metric").addEventListener("change", () => { if (snapshot) render(snapshot); });
new ResizeObserver(() => { if (snapshot) render(snapshot); }).observe(byId("chart-box"));
byId("accept").addEventListener("click", async () => {
  if (!window.confirm("Зафиксировать лидера и запустить финальный тест дня 90?")) return;
  byId("accept").disabled = true;
  const message = byId("decision-message");
  try {
    const response = await fetch("/api/decision", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({value: "1"})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    decisionSent = true;
    message.textContent = "Решение отправлено. Готовится закрытый тест.";
  } catch (error) {
    message.textContent = error.message;
    byId("accept").disabled = false;
  }
});
refresh();
