/* Local CSV/profile math reused from pt-page-lab.js; deterministic cosine grouping. */
(()=>{
function csvRows(text) {
  const first = text.replace(/^\uFEFF/, "").split(/\r?\n/, 1)[0];
  const delimiter = [";", ",", "\t"].sort(
    (a, b) => first.split(b).length - first.split(a).length,
  )[0];
  const rows = [];
  let row = [],
    cell = "",
    quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '"') {
      if (quoted && text[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (quoted || cell.trim() === "") quoted = !quoted;
      else throw Error("Кавычка внутри незаключённого поля CSV.");
    } else if (ch === delimiter && !quoted) {
      row.push(cell.trim());
      cell = "";
    } else if ((ch === "\n" || ch === "\r") && !quoted) {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(cell.trim());
      if (row.some((x) => x !== "")) rows.push(row);
      row = [];
      cell = "";
    } else cell += ch;
    if (rows.length > 10001)
      throw Error("Для браузерного примера допустимо до 10 000 строк.");
  }
  if (quoted) throw Error("В CSV не закрыты кавычки.");
  row.push(cell.trim());
  if (row.some((x) => x !== "")) rows.push(row);
  if(rows.length>10001)throw Error("Для браузерного примера допустимо до 10 000 строк.");
  if (rows.length < 2)
    throw Error("Нужны заголовок и хотя бы одна строка данных.");
  rows[0][0] = rows[0][0].replace(/^\uFEFF/, "");
  const columns = rows[0].map((x) => x.trim().toLowerCase());
  if (new Set(columns).size !== columns.length)
    throw Error("Имена столбцов повторяются.");
  for (const r of rows.slice(1))
    if (r.length !== columns.length)
      throw Error("Число полей в строках не совпадает с заголовком.");
  return { columns, rows: rows.slice(1) };
}
function parseCSV(text) {
  if(typeof text!=='string'||text.length>3*1024*1024)throw Error('Поддерживается CSV до 3 МБ.');
  const parsed = csvRows(text),
    { columns, rows } = parsed;
  const hi = columns.indexOf("host_id");
  if (hi >= 0) {
    const dims = columns
      .map((name, i) => ({ name, i }))
      .filter((x) => /^emb_\d+$/.test(x.name))
      .sort((a, b) => Number(a.name.slice(4)) - Number(b.name.slice(4)));
    if (dims.some((d,i)=>d.name !== 'emb_'+i)) throw Error('Координаты должны идти подряд от emb_0.');
    if (!dims.length || dims.length > 1024)
      throw Error("Ожидаются от 1 до 1024 столбцов emb_0, emb_1 и далее.");
    if (rows.length > 500)
      throw Error("Для интерактивного примера допустимо до 500 хостов.");
    const ids = new Set();
    const dataset = rows.map((row) => {
      const id = row[hi];
      if (!id || ids.has(id))
        throw Error("ID хостов должны быть заполнены и уникальны.");
      ids.add(id);
      const v = dims.map((d) => {
        if (row[d.i] === "") throw Error("В векторе есть пустое значение.");
        const x = Number(row[d.i]);
        if (!Number.isFinite(x))
          throw Error("Векторы должны содержать только конечные числа.");
        return x;
      });
      const norm = Math.hypot(...v);
      if (!norm || !Number.isFinite(norm))
        throw Error(
          "Нулевые или слишком большие векторы нельзя сравнить по косинусу.",
        );
      return { id, v, norm };
    });
    if (dataset.length < 2)
      throw Error("Для сравнения нужны хотя бы два хоста.");
    return {
      dataset,
      stats: { hosts: dataset.length, dimensions: dims.length },
      kind: "vectors",
    };
  }
  const si = ["src", "source", "src_host"]
      .map((k) => columns.indexOf(k))
      .find((i) => i >= 0),
    di = ["dst", "target", "dst_host"]
      .map((k) => columns.indexOf(k))
      .find((i) => i >= 0);
  if (si === undefined || di === undefined)
    throw Error("Нужны столбцы src и dst либо host_id и emb_0, emb_1…");
  const bi = columns.indexOf("bytes"),
    pi = columns.indexOf("packets"),
    porti = columns.indexOf("dst_port"),
    proti = columns.indexOf("proto");
  const map = new Map(),links=new Map();
  const get = (id) => {
    if (!id) throw Error("src и dst не должны быть пустыми.");
    if (!map.has(id))
      map.set(id, { id, v: new Array(20).fill(0), peers: new Set() });
    if (map.size > 500) throw Error("В примере поддерживается до 500 хостов.");
    return map.get(id);
  };
  let totalBytes = 0;
  const numeric = (row, index) => {
    if (index < 0) return 0;
    const x = Number(row[index]);
    if (!Number.isFinite(x) || x < 0)
      throw Error("bytes и packets должны быть неотрицательными числами.");
    return x;
  };
  for (const row of rows) {
    const a = get(row[si]),
      b = get(row[di]),
      bytes = numeric(row, bi),
      packets = numeric(row, pi);
    a.v[0]++;
    b.v[1]++;
    a.v[2] += bytes;
    b.v[3] += bytes;
    a.v[4] += packets;
    b.v[5] += packets;
    a.peers.add(b.id);
    b.peers.add(a.id);
    const service =
      (proti >= 0 ? row[proti] : "") + ":" + (porti >= 0 ? row[porti] : "");
    let hash = 0;
    for (const ch of service) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
    a.v[8 + (hash % 6)]++;
    b.v[14 + (hash % 6)]++;
    const key=JSON.stringify([a.id,b.id]);
    if(!links.has(key))links.set(key,{src:a.id,dst:b.id,flows:0,bytes:0});
    const link=links.get(key);link.flows++;link.bytes+=bytes;
    totalBytes += bytes;
  }
  if(!Number.isFinite(totalBytes)||[...map.values()].some(h=>h.v.some(x=>!Number.isFinite(x))))throw Error("Суммарные объёмы слишком велики для расчёта.");
  const dataset = [...map.values()].map((h) => {
    const activity={outgoing:h.v[0],incoming:h.v[1],sentBytes:h.v[2],receivedBytes:h.v[3],contacts:h.peers.size};
    h.v[6] = h.peers.size;
    h.v[7] = h.v[0] + h.v[1];
    h.v = h.v.map(Math.log1p);
    return { id: h.id, v: h.v,logValues:[...h.v],activity };
  });
  if (dataset.length < 2) throw Error("Для сравнения нужны хотя бы два хоста.");
  const scales = dataset[0].v.map((_, i) =>
    Math.max(1, ...dataset.map((h) => h.v[i])),
  );
  dataset.forEach((h) => {
    h.v = h.v.map((x, i) => x / scales[i]);
    h.norm = Math.hypot(...h.v);
  });
  return {
    dataset,
    stats: {
      hosts: dataset.length,
      flows: rows.length,
      bytes: totalBytes,
      dimensions: 20,
    },
    kind: "flows",
    connections:[...links.values()],
    networkEvidence:networkEvidence(columns,rows),
  };
}
// Observable traffic evidence stays separate from the model's embedding axes.
function networkEvidence(columns, rows) {
  const index = names => names.map(name => columns.indexOf(name)).find(i => i >= 0) ?? -1;
  const si = index(['src', 'source', 'src_host']), di = index(['dst', 'target', 'dst_host']);
  const fields = Object.fromEntries(['bytes', 'packets', 'resp_bytes', 'resp_packets', 'duration', 'proto', 'dst_port'].map(name => [name, columns.indexOf(name)]));
  const hosts = new Map();
  const get = id => {
    if (!hosts.has(id)) hosts.set(id, {outgoing: 0, incoming: 0, sentBytes: 0, receivedBytes: 0,
      sentPackets: 0, receivedPackets: 0, duration: 0, durations: 0, peers: new Set(),
      protocols: new Map(), servicesOut: new Map(), servicesIn: new Map(), missing: new Set()});
    return hosts.get(id);
  };
  const addCategory = (counts, value) => { if (value) counts.set(value, (counts.get(value) || 0) + 1); };
  for (const row of rows) {
    const a = get(row[si]), b = get(row[di]);
    if (row[si] === row[di]) continue;
    a.outgoing++; b.incoming++; a.peers.add(row[di]); b.peers.add(row[si]);
    const number = name => {
      const i = fields[name];
      if (i < 0 || row[i] === '') return null;
      const value = Number(row[i]);
      return Number.isFinite(value) && value >= 0 ? value : null;
    };
    for (const [field, sent, received] of [['bytes', 'sentBytes', 'receivedBytes'], ['packets', 'sentPackets', 'receivedPackets']]) {
      const forward = number(field), response = number('resp_' + field);
      if (forward === null) { a.missing.add(sent); b.missing.add(received); }
      else { a[sent] += forward; b[received] += forward; }
      if (fields['resp_' + field] >= 0) {
        if (response === null) { a.missing.add(received); b.missing.add(sent); }
        else { a[received] += response; b[sent] += response; }
      }
    }
    const duration = number('duration');
    for (const host of [a, b]) {
      if (duration === null) host.missing.add('duration');
      else { host.duration += duration; host.durations++; }
      if (fields.proto < 0 || !row[fields.proto]) host.missing.add('protocols');
      else addCategory(host.protocols, row[fields.proto]);
    }
    if (fields.dst_port < 0 || !row[fields.dst_port]) { a.missing.add('servicesOut'); b.missing.add('servicesIn'); }
    else { addCategory(a.servicesOut, row[fields.dst_port]); addCategory(b.servicesIn, row[fields.dst_port]); }
  }
  return {hosts, responseBytes: fields.resp_bytes >= 0, responsePackets: fields.resp_packets >= 0};
}

function explainPair(data, first, second) {
  if (first === second) throw Error('Выберите два разных устройства.');
  const a = data.dataset.find(h => h.id === first), b = data.dataset.find(h => h.id === second);
  if (!a || !b) throw Error('Устройство отсутствует в наборе.');
  const result = {a: first, b: second, cosine: cosine(a, b), model: data.model || null,
    available: false, note: 'Наблюдаемые характеристики трафика; не вклады признаков в решение модели.'};
  if (data.model?.method === 'multiday_codebook_plus' && a.v.length === 1024 && b.v.length === 1024) {
    result.modelBlocks = [[0,896,'Базовый профиль multiday_codebook'],[896,960,'Голова новых собеседников'],[960,1024,'Граф связей']]
      .map(([start,end,label]) => ({label,start,end,contribution:a.v.slice(start,end).reduce((sum,value,i)=>sum+(value/a.norm)*(b.v[start+i]/b.norm),0)}));
  }
  const evidence = (data.raw || data).networkEvidence;
  if (!evidence) return {...result, reason: 'В наборе есть только векторы. Для сетевого объяснения нужны записи трафика того же окна.'};
  const left = evidence.hosts.get(first), right = evidence.hosts.get(second);
  if (!left || !right || !left.outgoing && !left.incoming || !right.outgoing && !right.incoming)
    return {...result, reason: 'Для одного из устройств нет обмена с другими устройствами в этом окне.'};
  const features = [];
  const add = (key, label, x, y, unit = 'count') => {
    if (x === null || y === null || !Number.isFinite(x) || !Number.isFinite(y)) return;
    const difference = unit === 'share' ? Math.abs(x - y) : Math.abs(x - y) / Math.max(Math.abs(x), Math.abs(y), 1e-12);
    features.push({key, label, a: x, b: y, unit, difference, comparable: true,
      relation: difference > .1 ? 'different' : x > 0 && y > 0 ? 'similar' : 'no_evidence'});
  };
  for (const [key, label, unit] of [
    ['outgoing', 'Исходящие потоки', 'count'], ['incoming', 'Входящие потоки', 'count'],
    ['sentBytes', 'Отправлено байт', 'bytes'], ['receivedBytes', 'Получено байт', 'bytes'],
    ['sentPackets', 'Отправлено пакетов', 'count'], ['receivedPackets', 'Получено пакетов', 'count']])
    add(key, label, left.missing.has(key) ? null : left[key], right.missing.has(key) ? null : right[key], unit);
  add('peers', 'Уникальные собеседники', left.peers.size, right.peers.size);
  add('initiatorShare', 'Доля исходящих потоков', left.outgoing / (left.outgoing + left.incoming), right.outgoing / (right.outgoing + right.incoming), 'share');
  add('duration', 'Средняя длительность (ед. источника)', left.missing.has('duration') || !left.durations ? null : left.duration / left.durations,
    right.missing.has('duration') || !right.durations ? null : right.duration / right.durations, 'duration');
  const distributions = [];
  for (const [key, label] of [['protocols', 'Протоколы'], ['servicesOut', 'Порты назначения исходящих потоков'], ['servicesIn', 'Порты назначения входящих потоков']]) {
    const x = left[key], y = right[key], nx = [...x.values()].reduce((s, n) => s + n, 0), ny = [...y.values()].reduce((s, n) => s + n, 0);
    const shares = [...new Set([...x.keys(), ...y.keys()])].sort().map(value => ({value,
      a: nx && !left.missing.has(key) ? (x.get(value) || 0) / nx : null, b: ny && !right.missing.has(key) ? (y.get(value) || 0) / ny : null,
      countA: x.get(value) || 0, countB: y.get(value) || 0}));
    const distance = nx && ny && !left.missing.has(key) && !right.missing.has(key) ? shares.reduce((s, item) => s + Math.abs(item.a - item.b), 0) / 2 : null;
    distributions.push({key, label, shares, distance, relation: distance === null ? 'no_evidence' : distance <= .1 ? 'similar' : 'different'});
  }
  const common = [...left.peers].filter(id => right.peers.has(id)).sort();
  const onlyA = [...left.peers].filter(id => !right.peers.has(id)).sort(), onlyB = [...right.peers].filter(id => !left.peers.has(id)).sort();
  return {...result, available: true, features, distributions,
    similarities: features.filter(f => f.relation === 'similar').sort((a, b) => a.difference - b.difference),
    differences: features.filter(f => f.relation === 'different').sort((a, b) => b.difference - a.difference),
    contacts: {common, onlyA, onlyB, jaccard: common.length / new Set([...left.peers, ...right.peers]).size},
    responseBytes: evidence.responseBytes, responsePackets: evidence.responsePackets};
}

function project(dataset) {
  const n = dataset.length,
    d = dataset[0].v.length,
    mean = new Array(d).fill(0);
  dataset.forEach((h) => h.v.forEach((x, j) => (mean[j] += x / n)));
  const x = dataset.map((h) => h.v.map((v, j) => v - mean[j]));
  function axis(previous) {
    let v = Array.from({ length: d }, (_, j) =>
      Math.sin(j * 1.7 + (previous ? 1.1 : 0.4)),
    );
    for (let iter = 0; iter < 18; iter++) {
      let next = new Array(d).fill(0);
      for (const row of x) {
        const dot = row.reduce((s, z, j) => s + z * v[j], 0);
        row.forEach((z, j) => (next[j] += z * dot));
      }
      if (previous) {
        const dot = next.reduce((s, z, j) => s + z * previous[j], 0);
        next = next.map((z, j) => z - dot * previous[j]);
      }
      const norm = Math.hypot(...next);
      if (norm < 1e-12) return new Array(d).fill(0);
      v = next.map((z) => z / norm);
    }
    return v;
  }
  const a = axis(null),
    b = axis(a);
  return x.map((row, i) => ({
    x: row.reduce((s, z, j) => s + z * a[j], 0),
    y: row.reduce((s, z, j) => s + z * b[j], 0),
    hostId: dataset[i].id,
  }));
}

const cosine=(a,b)=>Math.max(-1,Math.min(1,a.v.reduce((sum,x,i)=>sum+x*b.v[i],0)/(a.norm*b.norm)));
function group(dataset,k=3){
 const rows=dataset.map(h=>h.v.map(x=>x/h.norm));k=Math.min(k,rows.length);
 const centers=[rows[0].slice()];
 while(centers.length<k){
  let best=-1,index=0;
  rows.forEach((v,i)=>{const dist=1-Math.max(...centers.map(c=>v.reduce((s,x,j)=>s+x*c[j],0)));if(dist>best){best=dist;index=i;}});
  centers.push(rows[index].slice());
 }
 let labels=new Array(rows.length).fill(0);
 for(let iteration=0;iteration<20;iteration++){
  const next=rows.map(v=>{let best=-Infinity,index=0;centers.forEach((c,i)=>{const score=v.reduce((s,x,j)=>s+x*c[j],0);if(score>best){best=score;index=i;}});return index;});
  const changed=next.some((v,i)=>v!==labels[i]);labels=next;
  for(let c=0;c<k;c++){
   const sum=new Array(rows[0].length).fill(0);rows.forEach((v,i)=>{if(labels[i]===c)v.forEach((x,j)=>sum[j]+=x);});
   const norm=Math.hypot(...sum);if(norm>1e-12)centers[c]=sum.map(x=>x/norm);
  }
  if(!changed&&iteration>0)break;
 }
 return labels;
}
function compareWindows(before,after,k=3){
 if(before.kind!==after.kind)throw Error('Оба окна должны иметь один формат: записи трафика или готовые векторы.');
 if(before.stats.dimensions!==after.stats.dimensions)throw Error('Число координат в окнах должно совпадать.');
 const flow=before.kind==='flows',all=[...before.dataset,...after.dataset];
 const scales=flow?Array.from({length:before.stats.dimensions},(_,i)=>Math.max(1,...all.map(h=>h.logValues[i]))):null;
 const prepare=data=>data.dataset.map(h=>{const v=flow?h.logValues.map((x,i)=>x/scales[i]):h.v.slice();return {...h,v,norm:Math.hypot(...v)};});
 const old=prepare(before),fresh=prepare(after),labels=group(old,k),centers=[];
 for(const label of [...new Set(labels)]){
  const sum=new Array(old[0].v.length).fill(0);old.forEach((h,i)=>{if(labels[i]===label)h.v.forEach((x,j)=>sum[j]+=x/h.norm);});const norm=Math.hypot(...sum);centers.push({label,v:sum.map(x=>norm?x/norm:0)});
 }
 const assignment=h=>{let best=-Infinity,result=centers[0].label;for(const center of centers){const score=h.v.reduce((s,x,i)=>s+x/h.norm*center.v[i],0);if(score>best){best=score;result=center.label;}}return result;};
 const contacts=(data,id)=>new Set((data.connections||[]).filter(l=>l.src===id||l.dst===id).map(l=>l.src===id?l.dst:l.src).filter(other=>other!==id));
 const beforeMap=new Map(old.map((h,i)=>[h.id,{host:h,group:labels[i]}]));
 const changes=fresh.filter(h=>beforeMap.has(h.id)).map(h=>{const prior=beforeMap.get(h.id),a=contacts(before,h.id),b=contacts(after,h.id);return {id:h.id,before:prior.host,after:h,similarity:cosine(prior.host,h),beforeGroup:prior.group,afterGroup:assignment(h),added:[...b].filter(id=>!a.has(id)),removed:[...a].filter(id=>!b.has(id)),beforeContacts:[...a],afterContacts:[...b]};}).sort((a,b)=>a.similarity-b.similarity||a.id.localeCompare(b.id));
 if(!changes.length)throw Error('В окнах нет общих ID устройств. Для сравнения нужны те же устройства.');
 const oldIds=new Set(old.map(h=>h.id)),newIds=new Set(fresh.map(h=>h.id));
 return {changes,newHosts:[...newIds].filter(id=>!oldIds.has(id)),missingHosts:[...oldIds].filter(id=>!newIds.has(id)),kind:before.kind};
}
window.PTLab={parseCSV,project,cosine,group,compareWindows,explainPair};
})();
