/* Model-backed pair explanations in the original research interface. */
(() => {
  "use strict";
  const root = document.getElementById("model-attribution");
  if (!root) return;
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const number = (x, digits = 4) =>
    new Intl.NumberFormat("ru", { maximumFractionDigits: digits }).format(x);
  const signed = (x) =>
    Math.abs(x) < 1e-10 ? "0" : (x >= 0 ? "+" : "−") + number(Math.abs(x));
  const records = count => `${number(count,1)} ${{one:'запись',few:'записи',many:'записей',other:'записи'}[new Intl.PluralRules('ru').select(count)]}`;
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
  const measure = find(".pair-traffic-measure");
  const grouping = find(".pair-grouping select");
  const caseChoice = find("#model-example");
  let catalogue, observations, exampleLoad = 0;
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
  find(".pair-direction").addEventListener("change", protocols);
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
  function groupLabel(row) {
    return row.label.replace(/^Исх\.\s*·?\s*/, '↑ Исходящий · ')
      .replace(/^Вх\.\s*·?\s*/, '↓ Входящий · ')
      .replace(/^Исходящий /, '↑ Исходящий ').replace(/^Входящий /, '↓ Входящий ');
  }
  function effect(value) {
    return mode === 'pair_distance' ? `${value < 0 ? 'сближает' : 'разводит'} ${report.a} и ${report.b}`
      : `в пользу ${value > 0 ? report.b : report.runner}`;
  }
  function conclusion(output) {
    const largest = sign => output.contributions.filter(row => row.value * sign > 1e-10)
      .sort((a,b) => Math.abs(b.value) - Math.abs(a.value))[0];
    const positive = largest(1), negative = largest(-1);
    const name = row => `«${groupLabel(row).replace(/^[↑↓] /, '')}»`;
    if (mode === 'pair_distance') {
      const parts = [];
      if (negative) parts.push(`${name(negative)} сильнее всего сближает пару`);
      if (positive) parts.push(`${name(positive)} сильнее всего разводит её`);
      return `Расстояние ${report.a} — ${report.b}: ${number(output.value)}; ${parts.join(', а ') || 'ненулевых вкладов нет'}.`;
    }
    const margin = output.value;
    const lead = Math.abs(margin) < 1e-7
      ? `${report.a} практически одинаково близок к ${report.b} и ${report.runner}`
      : `${report.a} ближе к ${margin > 0 ? report.b : report.runner}, чем к ${margin > 0 ? report.runner : report.b}`;
    const parts = [];
    if (positive) parts.push(`${name(positive)} сильнее всего поддерживает ${report.b}`);
    if (negative) parts.push(`${name(negative)} — ${report.runner}`);
    return `${lead}: ${parts.join(', а ') || 'ненулевых вкладов нет'}.`;
  }
  function contributions(output) {
    const groups = output.contributions.filter(row => Math.abs(row.value) > 1e-10)
      .sort((a,b) => Math.abs(b.value) - Math.abs(a.value));
    const maximum = Math.max(0, ...groups.map(row => Math.abs(row.value)));
    const step = 10 ** Math.floor(Math.log10(maximum || 1));
    const limit = Math.ceil((maximum || 1) / step) * step;
    const chart = el('div', undefined, 'pair-contribution-chart');
    chart.setAttribute('role','figure');
    chart.setAttribute('aria-label', `SHAP: вклады от нуля; результат ${number(output.value)}. ` +
      groups.map(row => `${groupLabel(row)}: ${signed(row.value)}, ${effect(row.value)}`).join('; '));
    const legend = el('div', undefined, 'pair-contribution-legend');
    for (const [text, preferred] of (mode === 'nearest_margin'
      ? [[`← В пользу ${report.runner}`, false], [`В пользу ${report.b} →`, true]]
      : [[`← Сближает ${report.a} и ${report.b}`, true], [`Разводит ${report.a} и ${report.b} →`, false]])) {
      legend.append(el('span', text, preferred ? 'pair-preferred-label' : 'pair-alternative-label'));
    }
    chart.append(legend);
    for (const group of groups) {
      const row = el('div', undefined, 'pair-effect-row');
      row.dataset.key = group.key;
      const heading = el('div', undefined, 'pair-effect-heading');
      const label = el('span', groupLabel(group));
      heading.append(label, el('strong', signed(group.value)));
      const count = report.traffic.a[group.key].flows;
      if (count <= 3 && Math.abs(group.value) >= maximum * .1) {
        const toggle = el('button', 'ⓘ', 'pair-support-toggle');
        toggle.type = 'button';
        toggle.setAttribute('aria-label', `${count ? 'Мало записей' : 'Нет записей устройства'}: ${groupLabel(group)}`);
        toggle.setAttribute('aria-expanded','false');
        const note = el('p', `У ${report.a} ${records(count)}, у ${report.b} ${records(report.traffic.b[group.key].flows)}; в фоне в среднем ${records(report.traffic.reference[group.key].flows)}. ${count ? 'Малое число записей может дать большой вклад. Устойчивость на других окнах и фонах не проверялась.' : 'Вклад возникает при замене фоновых групп: он не означает, что у устройства наблюдался этот трафик.'}`, 'pair-support-note');
        note.id = `pair-support-${group.key}`;
        note.hidden = true;
        toggle.setAttribute('aria-controls',note.id);
        toggle.addEventListener('click', () => {
          note.hidden = !note.hidden;
          toggle.setAttribute('aria-expanded',String(!note.hidden));
        });
        label.append(' ',toggle);
        row.append(heading,note);
      } else row.append(heading);
      const track = el('div', undefined, 'pair-effect-track');
      track.setAttribute('aria-hidden','true');
      const preferred = mode === 'nearest_margin' ? group.value > 0 : group.value < 0;
      const bar = el('i', undefined, preferred ? 'pair-preferred' : 'pair-alternative');
      const width = Math.abs(group.value) / limit * 50;
      bar.style.width = `${width}%`;
      bar.style.left = `${group.value >= 0 ? 50 : 50 - width}%`;
      track.append(bar);
      row.append(track);
      chart.append(row);
    }
    const axis = el('div', undefined, 'pair-contribution-axis');
    axis.setAttribute('aria-hidden','true');
    for (const multiple of [-1,-.5,0,.5,1]) axis.append(el('span', signed(limit * multiple)));
    chart.append(axis);
    if (!groups.length) chart.append(el('p','Ненулевых вкладов нет.'));
    plot.replaceChildren(chart);
    find('.pair-takeaway').textContent = conclusion(output);
  }
  function protocols() {
    if (!report) return;
    const runner = report.traffic.runner || (observations?.input_sha256 === report.input_sha256
      ? observations.groupings[report.grouping || 'protocol']?.[report.runner] : null);
    const sides = [{id:report.a, rows:report.traffic.a, cls:'a'}, {id:report.b, rows:report.traffic.b, cls:'b'},
      ...(runner ? [{id:report.runner, rows:runner, cls:'runner'}] : [])];
    const legend = find('.pair-protocol-legend');
    legend.replaceChildren(...sides.map(side => el('span',side.id,'pair-host-'+side.cls)));
    const direction = find('.pair-direction').value;
    const keys = Array.from({length:8},(_,i) => i).filter(i => direction === 'all' || (i < 4) === (direction === 'outgoing'));
    const shown = keys.filter(i => sides.some(side => side.rows[i].flows > 0) ||
      report.outputs.nearest_margin.contributions[i].value !== 0);
    const max = Math.max(1, ...sides.flatMap(side => shown.map(i => side.rows[i][protocolMeasure])));
    const rows = find('.pair-protocol-rows');
    rows.replaceChildren();
    for (const i of shown) {
      const row = el('div', undefined, 'pair-protocol-row');
      row.dataset.key = i;
      row.append(el('strong',groupLabel(report.traffic.a[i])));
      const values = el('div', undefined, 'pair-traffic-values');
      for (const side of sides) {
        const item = side.rows[i];
        const cell = el('div', undefined, 'pair-protocol-line');
        cell.setAttribute('aria-label',`${side.id}: ${number(item[protocolMeasure],0)}`);
        const track = el('span', undefined, 'pair-track'), bar = el('i', undefined, 'pair-host-'+side.cls);
        bar.style.width = `${100 * item[protocolMeasure] / max}%`;
        track.append(bar);
        cell.append(el('span',number(item[protocolMeasure],0)),track);
        values.append(cell);
      }
      row.append(values);
      rows.append(row);
    }
    if (!shown.length) rows.append(el('p','В этом направлении нет записей.'));
    if (!runner) rows.append(el('p',`Для ${report.runner} сводка трафика отсутствует.`, 'pair-observation-missing'));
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
    select.querySelector('option[value="nearest_margin"]').textContent = `${data.b} вместо ${data.runner}`;

    grouping.value = data.grouping || "protocol";
    grouping.disabled = !csv && !savedExample;
    find(".pair-protocols h3").textContent = data.grouping === "service" ? "Трафик по сервисам" : "Трафик по протоколам";
    const groups = occupiedGroups(data);

    const output = mode === "pair_distance" ? distance(data) : data.outputs[mode],
      margin = data.outputs.nearest_margin.value;
    facts.replaceChildren(
      fact("Расстояние пары", number(distance(data).value)),
      fact("Отрыв от " + data.runner, signed(margin)),
    );
    contributions(output);
    protocols();
    caption.textContent = "Вклады объясняют решение модели; справа — наблюдаемый трафик.";
    detailContent.replaceChildren(
      el("p", `В расчёте ${groups.length} непустых групп: ${data.grouping === "service" ? "сервис и направление" : "протокол и направление"}. Каждая запись относится к одной группе.`, "pair-groups-summary"),
      el("p", mode === "nearest_margin"
        ? `Объясняется cos(${data.a}, ${data.b}) − cos(${data.a}, ${data.runner}). Базовый отрыв ${signed(output.base_value)} — средняя разница при замене трафика ${data.a} фоновыми устройствами. Это не значение сетевого признака.`
        : `Расстояние = 1 − косинусное сходство. Базовое расстояние ${number(output.base_value)} рассчитано при замене трафика ${data.a} фоновыми устройствами.`),
      el("p", `Базовое значение ${number(output.base_value)} + сумма вкладов = ${number(output.value)}. Место ${data.b}: ${data.rank} из ${data.population.length-1}.`),
      el("p", "Справа — суммы исходных записей того же окна для устройства и обоих соседей; они не рассчитаны моделью. При замене группы меняются записи целиком, включая порты и собеседников. Эти столбцы не доказывают независимый или причинный эффект порта или объёма."),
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
    for (const text of ["Группа", ...(data.grouping === "service" ? ["Частые порты устройства"] : []), "Записей устройства", "В среднем в фоне", `Расстояние ${data.a} — ${data.b}`, `В пользу ${data.b} вместо ${data.runner}`])
      header.append(el("th", text));
    head.append(header);
    const tbody = el("tbody");
    groups.forEach(row => {
      const i = row.key;
      const tr = el("tr");
      tr.append(
        el("th", groupLabel(row)),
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
      if (list.observed_traffic && !observations) {
        observations = await api(list.observed_traffic.url);
        if (observations.schema !== "observed-traffic/1" || observations.input_sha256 !== data.input_sha256) {
          observations = null;
          throw Error("Сводка трафика относится к другому окну.");
        }
      }
      if (observations && observations.input_sha256 !== data.input_sha256)
        throw Error("Сводка трафика относится к другому окну.");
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
