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
    mode = "pair_cosine",
    protocolMeasure = "flows";
  root.append(
    el("p", "МОДЕЛЬ / ОБЪЯСНЕНИЕ", "pair-eyebrow"),
    el("h3", "Вклады характеристик в близость пары."),
  );
  root.append(
    el(
      "p",
      "Модель повторно кодирует трафик с разными сочетаниями групп трафика. SHAP показывает, что повысило близость пары, а что её снизило.",
      "pair-intro",
    ),
  );
  const actions = el("div", undefined, "pair-actions");
  const example = el(
    "button",
    "Разобрать реальную пару LANL ↗",
    "text-action",
  );
  example.type = "button";
  example.id = "load-model-explanation";
  const encode = el("button", "Найти соседей моделью", "text-action");
  encode.type = "button";
  encode.disabled = true;
  const calculate = el("button", "Рассчитать SHAP этой пары", "text-action");
  calculate.type = "button";
  calculate.disabled = true;
  actions.append(example, encode, calculate);
  root.append(actions);
  const status = el(
    "p",
    "Откройте сохранённый расчёт настоящей multiday_codebook или загрузите свой NetFlow.",
    "lab-small",
  );
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  root.append(status);
  const body = el("div", undefined, "pair-result");
  body.hidden = true;
  root.append(body);
  const title = el("h3"),
    provenance = el("p", undefined, "lab-small"),
    facts = el("div", undefined, "pair-facts");
  body.append(title, provenance, facts);
  const layout = el("div", undefined, "pair-explanation-layout");
  body.append(layout);
  const explanation = el("section", undefined, "pair-waterfall"),
    traffic = el("section", undefined, "pair-protocols");
  layout.append(explanation, traffic);
  const controls = el("label", "Что объяснить", "pair-measure");
  const select = el("select");
  select.setAttribute("aria-label", "Величина для SHAP-объяснения");
  for (const [value, text] of [
    ["pair_cosine", "Косинусное сходство пары"],
    ["nearest_margin", "Выбор этого соседа вместо следующего"],
  ]) {
    const option = el("option", text);
    option.value = value;
    select.append(option);
  }
  controls.append(select);
  explanation.append(controls);
  const plot = el("div", undefined, "pair-waterfall-scroll");
  plot.tabIndex = 0;
  plot.setAttribute("role", "region");
  plot.setAttribute(
    "aria-label",
    "График SHAP; на узком экране можно прокручивать по горизонтали",
  );
  explanation.append(plot);
  const caption = el("p", undefined, "lab-small");
  explanation.append(caption);
  const details = el("details", undefined, "pair-method");
  details.append(el("summary", "Фон, метод и все восемь вкладов"));
  body.append(details);
  const detailContent = el("div");
  details.append(detailContent);
  const save = el("button", "Сохранить объяснение JSON ↓", "text-action");
  save.type = "button";
  body.append(save);
  function message(text, error = false) {
    status.textContent = text;
    status.dataset.error = String(error);
  }
  function fact(label, value) {
    const item = el("div");
    item.append(el("span", label), el("strong", value));
    return item;
  }
  function waterfall(output) {
    const nonzero = output.contributions
      .filter((row) => Math.abs(row.value) > 1e-10)
      .sort((a, b) => Math.abs(a.value) - Math.abs(b.value));
    let cursor = output.base_value;
    const segments = nonzero
      .map((row) => {
        const start = cursor;
        cursor += row.value;
        return { ...row, start, end: cursor };
      })
      .reverse();
    const points = [
      output.base_value,
      output.value,
      ...segments.flatMap((row) => [row.start, row.end]),
    ];
    let min = Math.min(...points),
      max = Math.max(...points),
      span = max - min || 0.01;
    min -= span * 0.15;
    max += span * 0.15;
    span = max - min;
    const x = (value) => 310 + ((value - min) / span) * 660,
      height = 128 + Math.max(1, segments.length) * 59;
    const chart = svg("svg", {
      viewBox: `0 0 1060 ${height}`,
      role: "img",
      "aria-label": `SHAP: фон ${number(output.base_value)}, результат ${number(output.value)}`,
    });
    chart.append(
      svg("title", {}, "Вклады групп трафика в результат настоящей модели"),
    );
    chart.append(
      svg(
        "desc",
        {},
        segments.map((row) => `${row.label}: ${signed(row.value)}`).join("; "),
      ),
    );
    for (let i = 0; i < 5; i++) {
      const value = min + (span * i) / 4,
        px = x(value);
      chart.append(
        svg("line", {
          x1: px,
          y1: 30,
          x2: px,
          y2: height - 50,
          class: "pair-grid",
        }),
        svg(
          "text",
          {
            x: px,
            y: height - 20,
            "text-anchor": "middle",
            class: "pair-axis",
          },
          number(value, 3),
        ),
      );
    }
    chart.append(
      svg(
        "text",
        { x: 14, y: 22, class: "pair-axis" },
        "Группа сетевых характеристик",
      ),
    );
    chart.append(
      svg(
        "text",
        { x: 970, y: 22, "text-anchor": "end", class: "pair-axis" },
        mode === "pair_cosine"
          ? "Вклад в косинус"
          : "Вклад в преимущество перед другим соседом",
      ),
    );
    segments.forEach((row, index) => {
      const y = 46 + index * 59,
        left = Math.min(x(row.start), x(row.end)),
        right = Math.max(x(row.start), x(row.end)),
        w = Math.max(right - left, 1),
        direction = row.value >= 0 ? 1 : -1;
      chart.append(
        svg(
          "text",
          { x: 285, y: y + 13, "text-anchor": "end", class: "pair-feature" },
          row.label,
        ),
      );
      chart.append(
        svg(
          "text",
          { x: 285, y: y + 38, "text-anchor": "end", class: "pair-axis" },
          `${report.traffic.a[row.key].flows} потоков · фон ${report.traffic.reference[row.key].flows}`,
        ),
      );
      const tip = direction > 0 ? right : left,
        tail = direction > 0 ? left : right,
        shoulder = tip - direction * Math.min(11, w / 2);
      chart.append(
        svg("polygon", {
          points: `${tail},${y} ${shoulder},${y} ${tip},${y + 19} ${shoulder},${y + 38} ${tail},${y + 38}`,
          class: direction > 0 ? "pair-positive" : "pair-negative",
        }),
      );
      chart.append(
        svg(
          "text",
          {
            x: w > 108 ? (left + right) / 2 : right + 9,
            y: y + 24,
            "text-anchor": w > 108 ? "middle" : "start",
            class: w > 108 ? "pair-value-inside" : "pair-value",
          },
          signed(row.value),
        ),
      );
      chart.append(
        svg("line", {
          x1: x(row.start),
          x2: x(row.start),
          y1: y + 38,
          y2: y + 59,
          class: "pair-connector",
        }),
      );
    });
    const labelY = height - 45;
    chart.append(
      svg("line", {
        x1: x(output.base_value),
        x2: x(output.base_value),
        y1: height - 85,
        y2: height - 35,
        class: "pair-connector",
      }),
    );
    chart.append(
      svg(
        "text",
        { x: 14, y: labelY, class: "pair-baseline" },
        `Фон: ${number(output.base_value)}`,
      ),
    );
    chart.append(
      svg(
        "text",
        { x: 970, y: labelY, "text-anchor": "end", class: "pair-baseline" },
        `Результат: ${number(output.value)}`,
      ),
    );
    if (!segments.length)
      chart.append(
        svg(
          "text",
          { x: 620, y: 70, "text-anchor": "middle", class: "pair-feature" },
          "Вкладов, отличных от нуля, нет",
        ),
      );
    plot.replaceChildren(chart);
  }
  function protocols() {
    traffic.replaceChildren(
      el("h3", "Исходящий трафик по протоколам"),
      el("p", "Объёмы и частота обмена в наблюдаемом срезе.", "lab-small"),
    );
    const legend = el("div", undefined, "pair-protocol-legend");
    legend.append(
      el("span", report.a, "pair-host-a"),
      el("span", report.b, "pair-host-b"),
    );
    traffic.append(legend);
    const measure = el("select");
    measure.setAttribute("aria-label", "Показатель исходящего трафика");
    for (const [value, label] of [
      ["flows", "Количество потоков"],
      ["sent_bytes", "Отправленные байты"],
      ["packets", "Пакеты в обмене"],
    ]) {
      const option = el("option", label);
      option.value = value;
      measure.append(option);
    }
    measure.value = protocolMeasure;
    measure.addEventListener("change", () => {
      protocolMeasure = measure.value;
      protocols();
    });
    traffic.append(measure);
    const max = Math.max(
      1,
      ...report.traffic.a.slice(0, 4).map((row) => row[protocolMeasure]),
      ...report.traffic.b.slice(0, 4).map((row) => row[protocolMeasure]),
    );
    for (let i = 0; i < 4; i++) {
      const a = report.traffic.a[i],
        b = report.traffic.b[i],
        row = el("div", undefined, "pair-protocol-row");
      row.append(el("strong", a.protocol === "OTHER" ? "Другие" : a.protocol));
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
      traffic.append(row);
    }
    traffic.append(
      el(
        "p",
        "Каждая группа SHAP включает записи целиком: протокол, порты, собеседников, объёмы и время. Столбики справа — наблюдения; waterfall слева — ответ модели.",
        "lab-small",
      ),
    );
  }
  function verify(data) {
    if (
      data.schema !== "pair-shap/1" ||
      data.method !== "exact_group_shap" ||
      data.model?.method !== "multiday_codebook"
    )
      throw Error("Это не проверенный SHAP-расчёт multiday_codebook.");
    for (const name of ["pair_cosine", "nearest_margin"]) {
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
  function render(data) {
    verify(data);
    report = data;
    body.hidden = false;
    title.textContent = `${data.a} → ${data.b}`;
    provenance.textContent = `${data.model.method} · ${data.model.dimensions} координат · ${data.population.length} устройств в сравнении${data.data_window ? " · LANL, день " + data.data_window.day + " · срез из " + number(data.data_window.flows, 0) + " потоков" : ""}`;
    const output = data.outputs[mode],
      margin = data.outputs.nearest_margin.value;
    facts.replaceChildren(
      fact("Сходство пары", number(data.outputs.pair_cosine.value)),
      fact("Место соседа", `${data.rank} из ${data.population.length - 1}`),
      fact("Отрыв от " + data.runner, signed(margin)),
    );
    waterfall(output);
    protocols();
    caption.textContent =
      mode === "pair_cosine"
        ? `Положительный вклад повышает косинус, отрицательный снижает. Фон ${number(output.base_value)} + сумма восьми вкладов = ${number(output.value)}.`
        : `Объясняется cos(${data.a}, ${data.b}) − cos(${data.a}, ${data.runner}). ${Math.abs(margin) < 1e-7 ? "У двух соседей практически одинаковая близость; единственного победителя нет." : margin > 0 ? "Положительный отрыв означает преимущество выбранного соседа." : "Выбранный сосед уступает альтернативе."}`;
    detailContent.replaceChildren(
      el(
        "p",
        `Фон — трафик устройства ${data.reference} из того же окна. В записях выбранного устройства восемь групп трафика последовательно заменялись фоновыми; каждый раз заново запускался исходный encoder. Остальной трафик, список устройств и границы окна фиксированы.`,
      ),
      el(
        "p",
        `Точный групповой SHAP, ${data.model_calls} вычислений модели. Аддитивная погрешность: ${Number(output.additivity_error).toExponential(2)}. Это объяснение относительно выбранного фона, а не причинный эффект протокола.`,
      ),
    );
    const table = el("table"),
      head = el("thead"),
      header = el("tr");
    for (const text of ["Группа", "Вклад в сходство", "Вклад в выбор соседа"])
      header.append(el("th", text));
    head.append(header);
    const tbody = el("tbody");
    data.outputs.pair_cosine.contributions.forEach((row, i) => {
      const tr = el("tr");
      tr.append(
        el("th", row.label),
        el("td", signed(row.value)),
        el("td", signed(data.outputs.nearest_margin.contributions[i].value)),
      );
      tbody.append(tr);
    });
    table.append(head, tbody);
    detailContent.append(table);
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
    const response = await fetch(url, options),
      data = await response.json();
    if (!response.ok) throw Error(data.error || "Сервис модели недоступен.");
    return data;
  }
  async function loadExample() {
    const request = ++generation;
    example.disabled = true;
    body.hidden = true;
    message("Загружаю сохранённый расчёт настоящей модели…");
    try {
      const data = await api("/model/assets/leader-day90-pair.json");
      if (request !== generation) return;
      verify(data);
      csv = null;
      encode.disabled = true;
      calculate.disabled = true;
      window.PTResearch.installModelCase(data);
      render(data);
      message(
        "LANL, день 90. Выберите, что объяснить: сходство пары или выбор ближайшего соседа.",
      );
      root.scrollIntoView({
        behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
          ? "auto"
          : "smooth",
        block: "start",
      });
    } catch (error) {
      message(error.message, true);
    } finally {
      example.disabled = false;
    }
  }
  example.addEventListener("click", loadExample);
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
      encode.disabled = !csv;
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
        body: JSON.stringify({ csv, a: selected[0], b: selected[1] }),
      });
      while (request === generation) {
        const data = await api("/api/explanations/" + job.id);
        if (request !== generation) return;
        if (data.status === "failed")
          throw Error("Модель не смогла рассчитать объяснение.");
        if (data.status === "complete") {
          verify(data.result);
          window.PTResearch.installModelCase(data.result);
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
    setCSV(value) {
      generation++;
      csv = value;
      report = null;
      body.hidden = true;
      encode.disabled = !csv;
      calculate.disabled = true;
      message(
        "Сначала найдите соседей обученной моделью. Затем можно запросить SHAP выбранной пары.",
      );
    },
    selection(a, b, model) {
      if (pair && (pair[0] !== a || pair[1] !== b)) generation++;
      pair = [a, b];
      currentModel = model;
      calculate.disabled = !csv || model?.method !== "multiday_codebook";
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
