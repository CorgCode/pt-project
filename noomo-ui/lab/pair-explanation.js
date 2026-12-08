/* Model-backed pair explanations in the original research interface. */
(() => {
  "use strict";
  const root = document.getElementById("model-attribution");
  if (!root) return;
  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const svg = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs || {}))
      node.setAttribute(key, String(value));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const number = (x, digits = 4) =>
    new Intl.NumberFormat("ru", { maximumFractionDigits: digits }).format(x);
  const signed = (x) =>
    Math.abs(x) < 1e-10 ? "0" : (x >= 0 ? "+" : "−") + number(Math.abs(x));
  let report = null,
    csv = null,
    pair = null,
    currentModel = null,
    generation = 0,
    mode = "nearest_margin",
    protocolMeasure = "flows",
    savedExample = false, modelAccess = false;
  const find = (selector) => root.querySelector(selector);
  const example = find("#load-model-explanation"), encode = find("#encode-model-pair");
  const calculate = find("#calculate-model-pair"), status = find(".pair-status");
  const body = find(".pair-result"), title = find(".pair-title");
  const facts = find(".pair-facts"), select = find(".pair-measure select");
  const plot = find(".pair-waterfall-scroll"), caption = find(".pair-caption");
  const detailContent = find(".pair-method-content"), save = find(".pair-save");
  const measure = find(".pair-protocols select");
  const grouping = find(".pair-grouping select");
  const caseChoice = find("#model-example");
  let catalogue, exampleLoad = 0;
  async function examples() {
    if (!catalogue) {
      const data = await api("/model/assets/examples/index.json");
      if (data.schema !== "model-examples/1" || !Array.isArray(data.examples) || !data.examples.length)
        throw Error("Список модельных примеров повреждён.");
      catalogue = data;
      if (caseChoice) {
        caseChoice.replaceChildren(...data.examples.map(item => {
          const option = el("option", item.label); option.value = item.id; return option;
        }));
        caseChoice.value = data.default;
      }
    }
    return catalogue;
  }
  caseChoice?.addEventListener("change", () => loadExample({scroll:false, scheme:grouping.value, caseId:caseChoice.value}));
  grouping.addEventListener("change", () => {
    if (!csv) { loadExample({scroll: false, scheme: grouping.value}); return; }
    generation++; report = null; body.hidden = true;
    message("Группировка изменена. Запросите новый SHAP выбранной пары.");
  });
  measure.addEventListener("change", () => { protocolMeasure = measure.value; protocols(); });
  function message(text, error = false) {
    status.textContent = text;
    status.dataset.error = String(error);
    status.hidden = !text;
  }
  function fact(label, value) {
    const item = el("div");
    item.append(el("span", label), el("strong", value));
    return item;
  }
  function distance(data) {
    const cosine = data.outputs.pair_cosine;
    return data.outputs.pair_distance || {
      value: 1 - cosine.value,
      base_value: 1 - cosine.base_value,
      additivity_error: -cosine.additivity_error,
      contributions: cosine.contributions.map(row => ({ ...row, value: -row.value })),
    };
  }
  function effect(value) {
    return mode === "pair_distance" ? (value < 0 ? "сближает" : "разводит")
      : (value > 0 ? "за этого соседа" : "за альтернативу");
  }
  function waterfall(output) {
    const groups = output.contributions.filter(row => Math.abs(row.value) > 1e-10)
      .sort((a, b) => Math.abs(a.value) - Math.abs(b.value));
    let cursor = output.base_value;
    const segments = groups.map(row => {
      const start = cursor;
      cursor += row.value;
      return { ...row, start, end: cursor };
    }).reverse();
    const points = [output.base_value, output.value, ...segments.flatMap(row => [row.start, row.end])];
    const low = Math.min(...points), high = Math.max(...points), padding = (high - low || .01) * .15;
    const x = value => 310 + (value - low + padding) / (high - low + 2 * padding) * 660;
    const height = 128 + Math.max(1, segments.length) * 59;
    const chart = svg("svg", { viewBox: `0 0 1060 ${height}`, role: "img",
      "aria-label": `SHAP: фон ${number(output.base_value)}, результат ${number(output.value)}` });
    const text = (value, x, y, cls = "pair-axis", anchor = "start") =>
      svg("text", { x, y, class: cls, "text-anchor": anchor }, value);
    const vertical = (value, top, bottom, cls) =>
      svg("line", { x1: x(value), x2: x(value), y1: top, y2: bottom, class: cls });
    chart.append(svg("title", {}, "Вклады групп трафика в результат настоящей модели"),
      svg("desc", {}, segments.map(row => `${row.label}: ${signed(row.value)} — ${effect(row.value)}`).join("; ")));
    for (let i = 0; i < 5; i++) {
      const value = low - padding + (high - low + 2 * padding) * i / 4;
      chart.append(vertical(value, 30, height - 50, "pair-grid"),
        text(number(value, 3), x(value), height - 20, "pair-axis", "middle"));
    }
    chart.append(text("Группа сетевых характеристик", 14, 22),
      text(mode === "pair_distance" ? "Вклад в расстояние" : "Вклад в преимущество перед другим соседом",
        970, 22, "pair-axis", "end"));
    segments.forEach((row, index) => {
      const y = 46 + index * 59, left = Math.min(x(row.start), x(row.end));
      const right = Math.max(x(row.start), x(row.end)), width = Math.max(right - left, 1);
      const direction = row.value >= 0 ? 1 : -1;
      const tip = direction > 0 ? right : left, tail = direction > 0 ? left : right;
      const shoulder = tip - direction * Math.min(11, width / 2);
      chart.append(text(row.label, 285, y + 13, "pair-feature", "end"),
        text(effect(row.value),
          285, y + 38, "pair-axis", "end"),
        svg("polygon", { points: `${tail},${y} ${shoulder},${y} ${tip},${y + 19} ${shoulder},${y + 38} ${tail},${y + 38}`,
          class: direction > 0 ? "pair-positive" : "pair-negative" }),
        text(signed(row.value), width > 108 ? (left + right) / 2 : right + 9, y + 24,
          width > 108 ? "pair-value-inside" : "pair-value", width > 108 ? "middle" : "start"),
        vertical(row.start, y + 38, y + 59, "pair-connector"));
    });
    chart.append(vertical(output.base_value, height - 85, height - 35, "pair-connector"),
      text(`Фон: ${number(output.base_value)}`, 14, height - 45, "pair-baseline"),
      text(`Результат: ${number(output.value)}`, 970, height - 45, "pair-baseline", "end"));
    if (!segments.length) chart.append(text("Вкладов, отличных от нуля, нет", 620, 70, "pair-feature", "middle"));
    plot.replaceChildren(chart);
  }
  function protocols() {
    find(".pair-protocol-legend .pair-host-a").textContent = report.a;
    find(".pair-protocol-legend .pair-host-b").textContent = report.b;
    const rows = find(".pair-protocol-rows");
    rows.replaceChildren();
    const max = Math.max(
      1,
      ...report.traffic.a.slice(0, 4).map((row) => row[protocolMeasure]),
      ...report.traffic.b.slice(0, 4).map((row) => row[protocolMeasure]),
    );
    for (let i = 0; i < 4; i++) {
      if (!report.traffic.a[i].flows && !report.traffic.b[i].flows) continue;
      const a = report.traffic.a[i],
        b = report.traffic.b[i],
        row = el("div", undefined, "pair-protocol-row");
      row.append(el("strong", a.service || (a.protocol === "OTHER" ? "Другие" : a.protocol)));
      for (const [item, cls] of [
        [a, "a"],
        [b, "b"],
      ]) {
        const line = el("div", undefined, "pair-protocol-line"),
          track = el("span", undefined, "pair-track"),
          bar = el("i", undefined, "pair-host-" + cls);
        bar.style.width = (100 * item[protocolMeasure]) / max + "%";
        track.append(bar);
        line.append(track, el("span", number(item[protocolMeasure], 0)));
        row.append(line);
      }
      rows.append(row);
    }
  }

  function verifyDistance(data) {
    if (!data.outputs.pair_distance) return;
    const cosine = data.outputs.pair_cosine, result = data.outputs.pair_distance;
    if (Math.abs(result.value - (1 - cosine.value)) > 1e-8 ||
        Math.abs(result.base_value - (1 - cosine.base_value)) > 1e-8 ||
        result.contributions.some((row, i) => row.key !== cosine.contributions[i].key ||
          Math.abs(row.value + cosine.contributions[i].value) > 1e-8))
      throw Error("Вклады расстояния не соответствуют косинусному сходству.");
  }
  function verify(data) {
    if (
      data.schema !== "pair-shap/1" ||
      data.method !== "exact_group_shap" ||
      data.model?.method !== "multiday_codebook" ||
      !["service", "protocol"].includes(data.grouping || "protocol")
    )
      throw Error("Это не проверенный SHAP-расчёт multiday_codebook.");
    for (const name of ["pair_cosine", "nearest_margin", ...(data.outputs?.pair_distance ? ["pair_distance"] : [])]) {
      const output = data.outputs[name];
      if (
        !output ||
        output.contributions.length !== 8 ||
        ![
          output.base_value,
          output.value,
          ...output.contributions.map((row) => row.value),
        ].every(Number.isFinite) ||
        Math.abs(
          output.base_value +
            output.contributions.reduce((sum, row) => sum + row.value, 0) -
            output.value,
        ) > 1e-8
      )
        throw Error("Вклады не складываются в результат модели.");
    }
  }
  function occupiedGroups(data) {
    return data.outputs.pair_cosine.contributions.filter(row =>
      data.traffic.a[row.key].flows > 0 || data.traffic.reference[row.key].flows > 0);
  }
  function render(data) {
    verify(data);
    verifyDistance(data);
    report = data;
    body.hidden = false;
    title.textContent = `${data.a} → ${data.b}`;

    grouping.value = data.grouping || "protocol";
    grouping.disabled = !csv && !savedExample;
    find(".pair-protocols h3").textContent = data.grouping === "service" ? "Исходящий трафик по сервисам" : "Исходящий трафик по протоколам";
    const groups = occupiedGroups(data);
    find(".pair-groups-summary").textContent = `В расчёте ${groups.length} непустых групп: ${data.grouping === "service" ? "сервис и направление" : "протокол и направление"}. Исх. — записи от устройства, вх. — записи к нему. Каждая запись относится к одной группе.`;
    const output = mode === "pair_distance" ? distance(data) : data.outputs[mode],
      margin = data.outputs.nearest_margin.value;
    facts.replaceChildren(
      fact("Расстояние пары", number(distance(data).value)),
      fact("Место соседа", `${data.rank} из ${data.population.length - 1}`),
      fact("Отрыв от " + data.runner, signed(margin)),
    );
    waterfall(output);
    protocols();
    caption.textContent =
      mode === "pair_distance"
        ? `Расстояние = 1 − косинусное сходство: меньше — ближе. Отрицательный вклад сближает пару, положительный разводит. Фон ${number(output.base_value)} + сумма вкладов = ${number(output.value)}.`
        : `Объясняется cos(${data.a}, ${data.b}) − cos(${data.a}, ${data.runner}). ${Math.abs(margin) < 1e-7 ? "У двух соседей практически одинаковая близость; единственного победителя нет." : margin > 0 ? "Положительный отрыв означает преимущество выбранного соседа." : "Выбранный сосед уступает альтернативе."}`;
    detailContent.replaceChildren(
      el(
        "p",
        `Фон: ${(data.background_hosts || [data.reference]).join(", ")}. ${data.background_size > 1 ? "Вклады усреднены по фоновым устройствам." : "Использовано одно фоновое устройство."} ${groups.length} непустых групп трафика выбранного устройства заменялись фоновыми с повторным запуском модели. Остальной трафик, список устройств и окно фиксированы.`,
      ),
      el(
        "p",
        `Точный групповой SHAP, ${data.model_calls} вычислений модели. Аддитивная погрешность: ${Number(output.additivity_error).toExponential(2)}. Это объяснение относительно выбранного фона, а не причинный эффект протокола.`,
      ),
    );
    if (!data.outputs.pair_distance) detailContent.append(el("p",
      "Для сохранённого примера расстояние и его вклады получены точным преобразованием 1 − сходство: знаки SHAP инвертированы, модель повторно не запускалась."));
    const table = el("table"),
      head = el("thead"),
      header = el("tr");
    for (const text of ["Группа", ...(data.grouping === "service" ? ["Частые порты устройства"] : []), "Записей устройства", "В среднем в фоне", "Вклад в расстояние", "Вклад в выбор соседа"])
      header.append(el("th", text));
    head.append(header);
    const tbody = el("tbody");
    groups.forEach(row => {
      const i = row.key;
      const tr = el("tr");
      tr.append(
        el("th", row.label),
        ...(data.grouping === "service" ? [el("td", (data.traffic.a[i].ports || []).join(", ") || "—")] : []),
        el("td", number(data.traffic.a[i].flows, 0)),
        el("td", number(data.traffic.reference[i].flows, 1)),
        el("td", signed(-row.value)),
        el("td", signed(data.outputs.nearest_margin.contributions[i].value)),
      );
      tbody.append(tr);
    });
    table.append(head, tbody);
    detailContent.append(table);
    if (data.grouping === "service") detailContent.append(el("p", "Классы по порту назначения: инфраструктура и служебный обмен, веб, удалённый доступ, прочее. Обезличенные Port… не расшифровываются. ICMP относится к прочему. UDP/514 — инфраструктура, TCP/514 — удалённый доступ. Номер порта не подтверждает приложение."));
    detailContent.append(el("p", "Группы выбраны по входам модели: направление, собеседник, протокол, порт назначения и число записей обмена. Размеры групп не выравниваются: малое число записей не означает малое влияние. Пустые группы исключены из таблицы; нулевой вклад непустой группы сохраняется."));
    detailContent.append(el("p", `${data.model.method} · ${data.model.dimensions} координат · ${data.population.length} устройств${data.data_window ? " · LANL, день " + data.data_window.day : ""}`));
    detailContent.append(
      el(
        "p",
        `Checkpoint SHA-256: ${data.model.checkpoint_sha256 || "нет в метаданных"}`,
        "pair-hash",
      ),
    );
    requestAnimationFrame(() => window.ScrollTrigger?.refresh());
    if (data.data_window)
      detailContent.append(
        el(
          "p",
          "Показан иллюстративный срез дня 90. Это объяснение конкретной пары, а не переоценка полного benchmark-окна.",
          "lab-small",
        ),
      );
  }
  async function api(url, options) {
    let response;
    try { response = await fetch(url, {cache: "no-store", ...options}); }
    catch { throw Error("Нет связи с сервером. Попробуйте ещё раз."); }
    const data = await response.json();
    if (!response.ok) {
      const error = Error(data.error ||
        (response.status === 404 ? "Файл расчёта не найден. Обновите страницу или сообщите об ошибке." :
         `Не удалось получить ответ сервера (HTTP ${response.status}).`));
      error.status = response.status;
      throw error;
    }
    return data;
  }
  async function loadExample({scroll = true, scheme = "service", caseId} = {}) {
    const request = ++generation;
    const load = ++exampleLoad;
    example.disabled = true;
    root.setAttribute("aria-busy", "true");
    save.disabled = true;
    message("Загружаю сохранённый расчёт настоящей модели…");
    try {
      const list = await examples();
      const entry = list.examples.find(item => item.id === (caseId || caseChoice?.value || list.default));
      if (!entry) throw Error("Выбранный модельный пример не найден.");
      let data = await api(entry.protocol);
      verify(data);
      if (scheme === "service") {
        const service = await api(entry.service);
        if (service.base_sha256 !== data.sha256 || service.result.input_sha256 !== data.input_sha256 ||
            service.result.a !== data.a || service.result.b !== data.b)
          throw Error("Сохранённые группировки относятся к разным данным. Обновите страницу.");
        data = {...data, ...service.result};
      }
      if (request !== generation) return;
      verify(data);
      csv = null;
      savedExample = true;
      encode.hidden = calculate.hidden = true;
      signIn.hidden = true;
      grouping.disabled = false;
      if (caseChoice) caseChoice.value = entry.id;
      encode.disabled = true;
      calculate.disabled = true;
      window.PTResearch.installModelCase(data);
      render(data);
      message("Расчёт выполнен заранее на оригинальной модели. Обе группировки доступны в переключателе выше.");
      if (scroll) root.scrollIntoView({
        behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
          ? "auto"
          : "smooth",
        block: "start",
      });
    } catch (error) {
      if (request === generation) {
        body.hidden = true;
        message(error.message, true);
      }
    } finally {
      if (load === exampleLoad) {
        example.disabled = false;
        save.disabled = false;
        root.removeAttribute("aria-busy");
      }
    }
  }
  example.addEventListener("click", () => loadExample());
  const signIn = find("#model-sign-in");
  async function access() {
    try {
      const state = await api("/api/model-access");
      modelAccess = state.authenticated && state.configured;
      if (savedExample || !csv) return;
      encode.disabled = !modelAccess;
      signIn.hidden = state.authenticated;
      message(modelAccess ? "Найдите соседей моделью, затем рассчитайте SHAP выбранной пары."
        : state.authenticated ? "Онлайн-расчёт не подключён. Готовый пример доступен без него."
        : "Для расчёта по своим данным войдите в аккаунт.");
    } catch {
      if (!savedExample && csv) {
        signIn.hidden = true;
        message("Онлайн-расчёт не подключён. Готовый пример доступен без него.");
      }
    }
  }
  encode.addEventListener("click", async () => {
    if (!csv) return;
    const request = ++generation;
    encode.disabled = true;
    report = null;
    body.hidden = true;
    message("Модель кодирует устройства и ищет соседей…");
    try {
      const data = await api("/api/inference/embeddings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csv }),
      });
      if (request !== generation) return;
      if (data.provenance?.method !== "multiday_codebook")
        throw Error(
          "Сервис сейчас использует другую модель. Для этого разбора нужна multiday_codebook.",
        );
      window.PTResearch.installModelVectors(data);
      message(
        "Соседи найдены по эмбеддингам модели. Выберите пару и рассчитайте SHAP.",
      );
    } catch (error) {
      message(error.message, true);
    } finally {
      encode.disabled = !csv || !modelAccess;
    }
  });
  calculate.addEventListener("click", async () => {
    if (!csv || !pair) return;
    const request = ++generation,
      selected = [...pair];
    calculate.disabled = true;
    body.hidden = true;
    message("Запрашиваю объяснение у модели…");
    try {
      const job = await api("/api/explanations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csv, a: selected[0], b: selected[1], grouping: grouping.value }),
      });
      let failures = 0;
      while (request === generation) {
        let data;
        try {
          data = await api("/api/explanations/" + job.id);
          failures = 0;
        } catch (error) {
          if (error.status && ![502, 503, 504].includes(error.status) || ++failures > 30) throw error;
          message("Восстанавливаю связь с сервером расчёта…");
          await new Promise(resolve => setTimeout(resolve, 1000));
          continue;
        }
        if (request !== generation) return;
        if (data.status === "failed")
          throw Error("Модель не смогла рассчитать объяснение.");
        if (data.status === "complete") {
          verify(data.result);
          window.PTResearch.installModelCase(data.result, "Расчёт модели");
          render(data.result);
          message("Расчёт модели завершён. Вклады проверены на аддитивность.");
          return;
        }
        message(
          `Модель: ${data.completed || 0} из ${data.total || 256} вычислений…`,
        );
        await new Promise((resolve) => setTimeout(resolve, 750));
      }
    } catch (error) {
      if (request === generation) message(error.message, true);
    } finally {
      calculate.disabled = !csv || currentModel?.method !== "multiday_codebook";
    }
  });
  select.addEventListener("change", () => {
    mode = select.value;
    if (report) render(report);
  });
  save.addEventListener("click", () => {
    if (!report) return;
    const url = URL.createObjectURL(
        new Blob([JSON.stringify(report, null, 2)], {
          type: "application/json",
        }),
      ),
      link = el("a");
    link.href = url;
    link.download = "pair-model-shap.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  window.PTPairExplanation = {
    loadExample,
    setCSV(value) {
      generation++;
      savedExample = false;
      csv = value;
      encode.hidden = calculate.hidden = !csv;
      signIn.hidden = !csv || modelAccess;
      grouping.disabled = !csv && !savedExample;
      grouping.value = "service";
      report = null;
      body.hidden = true;
      encode.disabled = !csv || !modelAccess;
      calculate.disabled = true;
      message(csv ? "Проверяю подключение для расчёта по своим данным…"
        : "Для модельного разбора откройте готовый пример LANL или загрузите полный NetFlow.");
      if (csv) access();
    },
    selection(a, b, model) {
      if (pair && (pair[0] !== a || pair[1] !== b)) generation++;
      pair = [a, b];
      currentModel = model;
      calculate.disabled = !modelAccess || !csv || model?.method !== "multiday_codebook";
      if (report && (report.a !== a || report.b !== b)) {
        body.hidden = true;
        message(
          csv
            ? "Для выбранной пары нужен отдельный SHAP-расчёт."
            : "Для этой пары нет сохранённого SHAP. Загрузите NetFlow для нового расчёта или откройте исходную пару LANL.",
        );
      } else if (report) body.hidden = false;
    },
    render,
  };
})();
