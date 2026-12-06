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
  const map = new Map(),links=new Map(),services=new Map();
  const serviceColumns = [["ports", porti], ["protocols", proti]].filter(([, i]) => i >= 0);
  const observedServices = () => Object.fromEntries(serviceColumns.map(([key]) => [key, new Set()]));
  const get = (id) => {
    if (!id) throw Error("src и dst не должны быть пустыми.");
    if (!map.has(id))
      map.set(id, {
        id, v: new Array(20).fill(0), peers: new Set(),
        traffic: {outgoing:observedServices(), incoming:observedServices()},
      });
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
    for (const [key, i] of serviceColumns) {
      if (!row[i]) continue;
      const value = key === "protocols" ? row[i].toUpperCase() : row[i];
      a.traffic.outgoing[key].add(value);
      b.traffic.incoming[key].add(value);
    }
    const service =
      (proti >= 0 ? row[proti] : "") + ":" + (porti >= 0 ? row[porti] : "");
    const protocol = proti >= 0 ? row[proti].toUpperCase() : "";
    const port = porti >= 0 ? row[porti] : "";
    if (port) {
      const key = JSON.stringify([b.id, protocol, port]);
      if (!services.has(key)) services.set(key, {hostId:b.id, protocol, port, flows:0});
      services.get(key).flows++;
    }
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
    for (const [direction, offset] of [["outgoing", 0], ["incoming", 1]]) {
      const observed = h.traffic[direction];
      observed.flows = h.v[offset];
      if (bi >= 0) observed.bytes = h.v[2 + offset];
      if (pi >= 0) observed.packets = h.v[4 + offset];
    }
    h.v[6] = h.peers.size;
    h.v[7] = h.v[0] + h.v[1];
    h.v = h.v.map(Math.log1p);
    return { id: h.id, v: h.v,logValues:[...h.v],activity,traffic:h.traffic };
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
    services:[...services.values()],
  };
}
function trafficComparisonRows(a, b) {
  if (!a.traffic || !b.traffic) return [];
  const format = new Intl.NumberFormat("ru-RU");
  return [["outgoing", "Исходящие"], ["incoming", "Входящие"]].map(([direction, label]) => {
    const first = a.traffic[direction], second = b.traffic[direction];
    const parts = [];
    for (const [key, unit] of [["flows", "записей"], ["bytes", "байт"], ["packets", "пакетов"]]) {
      if (first[key] !== undefined && second[key] !== undefined)
        parts.push(`${format.format(first[key])} / ${format.format(second[key])} ${unit}`);
    }
    for (const [key, name] of [["ports", "общие порты назначения"], ["protocols", "общие протоколы"]]) {
      if (!first[key]?.size || !second[key]?.size) continue;
      const shared = [...first[key]].filter(value => second[key].has(value)).sort();
      const values = shared.slice(0,12).join(", ");
      const more = shared.length > 12 ? ` и ещё ${shared.length-12}` : "";
      parts.push(`${name} — ${values || "нет"}${more}`);
    }
    return `${label}: ${parts.join(" · ")}.`;
  });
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

const unit = host => host.v.map(value => value / host.norm);
const dot = (a,b) => a.reduce((sum,value,i)=>sum+value*b[i],0);
const clampCosine = score => Math.max(-1,Math.min(1,score));
const cosine = (a,b) => clampCosine(a.v.reduce((sum,value,i)=>
  sum+(value/a.norm)*(b.v[i]/b.norm),0));
function fitGroups(dataset,k=3){
 const order = dataset.map((_, index) => index).sort((a,b) => {
  const x = dataset[a].id, y = dataset[b].id;
  return x < y ? -1 : x > y ? 1 : 0;
 });
 const rows=order.map(index=>unit(dataset[index]));k=Math.min(k,rows.length);
 const centers=[rows[0].slice()];
 while(centers.length<k){
  let best=-Infinity,index=0;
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
 const inputLabels = new Array(rows.length);
 order.forEach((index, sortedIndex) => { inputLabels[index] = labels[sortedIndex]; });
 return {labels:inputLabels, centers};
}
function group(dataset,k=3){ return fitGroups(dataset,k).labels; }
function groupProfiles(data, labels) {
  const membersByGroup = new Map();
  const groupByHost = new Map();
  for (const [i, host] of data.dataset.entries()) {
    const label = labels[i];
    if (!membersByGroup.has(label)) membersByGroup.set(label, []);
    membersByGroup.get(label).push(host);
    groupByHost.set(host.id, label);
  }
  const servicesByGroup = new Map();
  for (const {hostId, protocol, port, flows} of data.services || []) {
    const label = groupByHost.get(hostId);
    if (!servicesByGroup.has(label)) servicesByGroup.set(label, new Map());
    const services = servicesByGroup.get(label);
    const key = JSON.stringify([protocol, port]);
    if (!services.has(key)) services.set(key, {protocol, port, hosts:0, flows:0});
    const service = services.get(key);
    service.hosts++;
    service.flows += flows;
  }
  return [...membersByGroup].sort(([a],[b]) => a-b).map(([label, hosts]) => {
    const rows = hosts.map(unit);
    // Mean pairwise cosine from the sum of the unit vectors, without comparing every pair.
    const sum = rows[0].map((_, i) => rows.reduce((total,row) => total + row[i],0));
    const size = hosts.length;
    const squaredNorm = dot(sum,sum);
    const cohesion = size > 1 ? clampCosine((squaredNorm-size)/(size*(size-1))) : null;
    const norm = Math.sqrt(squaredNorm);
    const center = norm > 1e-12 ? sum.map(value => value/norm) : null;
    const members = hosts.map((host,i) => ({
      id: host.id,
      similarity: center ? clampCosine(dot(rows[i],center)) : null,
    })).sort((a,b) => (b.similarity ?? 0)-(a.similarity ?? 0) || a.id.localeCompare(b.id));
    const services = [...(servicesByGroup.get(label)?.values() || [])]
      .sort((a,b) => b.hosts-a.hosts || b.flows-a.flows || a.port.localeCompare(b.port)
        || a.protocol.localeCompare(b.protocol));
    return {label, size, cohesion, members, services};
  });
}
function compareWindows(before,after,k=3){
 if(before.kind!==after.kind)throw Error('Оба окна должны иметь один формат: записи трафика или готовые векторы.');
 if(before.stats.dimensions!==after.stats.dimensions)throw Error('Число координат в окнах должно совпадать.');
 const flow=before.kind==='flows',all=[...before.dataset,...after.dataset];
 const scales=flow?Array.from({length:before.stats.dimensions},(_,i)=>Math.max(1,...all.map(h=>h.logValues[i]))):null;
 const prepare=data=>data.dataset.map(h=>{const v=flow?h.logValues.map((x,i)=>x/scales[i]):h.v.slice();return {...h,v,norm:Math.hypot(...v)};});
 const old=prepare(before),fresh=prepare(after);
 const {labels, centers}=fitGroups(old,k);
 const present=[...new Set(labels)].sort((a,b)=>a-b);
 function assignment(host){
  const vector=unit(host);
  let best=-Infinity,result=present[0];
  for(const label of present){
   const score=dot(vector,centers[label]);
   if(score>best){best=score;result=label;}
  }
  return result;
 }
 function contactIndex(data){
  const index=new Map(data.dataset.map(host=>[host.id,new Set()]));
  for(const {src,dst} of data.connections||[]){
   if(src===dst)continue;
   index.get(src).add(dst);
   index.get(dst).add(src);
  }
  return index;
 }
 const oldContacts=contactIndex(before),newContacts=contactIndex(after);
 const beforeMap=new Map(old.map((h,i)=>[h.id,{host:h,group:labels[i]}]));
 const changes=fresh.filter(h=>beforeMap.has(h.id)).map(h=>{const prior=beforeMap.get(h.id),a=oldContacts.get(h.id),b=newContacts.get(h.id);return {id:h.id,before:prior.host,after:h,similarity:cosine(prior.host,h),beforeGroup:prior.group,afterGroup:assignment(h),added:[...b].filter(id=>!a.has(id)),removed:[...a].filter(id=>!b.has(id)),beforeContacts:[...a],afterContacts:[...b]};}).sort((a,b)=>a.similarity-b.similarity||a.id.localeCompare(b.id));
 if(!changes.length)throw Error('В окнах нет общих ID устройств. Для сравнения нужны те же устройства.');
 const oldIds=new Set(old.map(h=>h.id)),newIds=new Set(fresh.map(h=>h.id));
 return {changes,newHosts:[...newIds].filter(id=>!oldIds.has(id)),missingHosts:[...oldIds].filter(id=>!newIds.has(id)),kind:before.kind};
}
window.PTLab={parseCSV,project,unit,cosine,group,groupProfiles,compareWindows,trafficComparisonRows};
})();
