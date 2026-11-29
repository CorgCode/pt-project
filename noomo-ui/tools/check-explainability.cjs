const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const corePath = path.join(__dirname,'../lab/core.js');
const context = {window:{}};vm.createContext(context);vm.runInContext(fs.readFileSync(corePath,'utf8'),context);
const math=context.window.PTLab;
const plain=x=>JSON.parse(JSON.stringify(x));
const csv='src,dst,proto,dst_port,bytes,packets,resp_bytes,resp_packets,duration\nA,S,TCP,443,100,2,300,4,2\nB,S,TCP,443,100,2,300,4,2\nS,C,UDP,53,50,1,20,1,8\nA,A,TCP,22,999,99,999,99,99';
const data=math.parseCSV(csv), identical=math.explainPair(data,'A','B');
assert.equal(identical.available,true);
const feature=(report,key)=>report.features.find(f=>f.key===key);
assert.equal(feature(identical,'sentBytes').a,100);
assert.equal(feature(identical,'receivedBytes').a,300);
assert.equal(feature(identical,'sentPackets').a,2);
assert.equal(feature(identical,'receivedPackets').a,4);
assert.equal(feature(identical,'outgoing').a,1);
assert.equal(feature(identical,'incoming').a,0);
assert.equal(feature(identical,'duration').a,2);
assert(!identical.similarities.some(f=>f.key==='incoming'));
assert.equal(identical.differences.length,0);
assert.deepEqual(plain(identical.contacts.common),['S']);
assert.equal(identical.distributions.find(d=>d.key==='protocols').distance,0);
assert.equal(identical.distributions.find(d=>d.key==='servicesIn').distance,null);
const different=math.explainPair(data,'A','C'),reverse=math.explainPair(data,'C','A');
assert.equal(different.distributions[0].distance,1);
assert(different.differences.length);
assert.deepEqual(plain(different.features.map(f=>f.difference)),plain(reverse.features.map(f=>f.difference)));
const minimal=math.parseCSV('src,dst\nA,S\nB,S');
assert(!math.explainPair(minimal,'A','B').features.some(f=>f.key==='sentBytes'));
assert.equal(math.explainPair(minimal,'A','B').distributions[0].distance,null);
const incomplete=math.parseCSV('src,dst,proto,dst_port,bytes\nA,S,TCP,443,10\nA,S,,,10\nB,S,TCP,443,10');
assert.equal(math.explainPair(incomplete,'A','B').distributions[0].distance,null);
assert.equal(math.explainPair(incomplete,'A','B').distributions[0].shares[0].a,null);
const proportions=math.parseCSV('src,dst,proto,bytes\nA,S,TCP,10\nA,S,UDP,10\nA,S,UDP,10\nB,S,TCP,10\nB,S,TCP,10\nB,S,TCP,10');
assert(Math.abs(math.explainPair(proportions,'A','B').distributions[0].distance-2/3)<1e-12);
assert.equal(math.explainPair(data,'A','S').contacts.jaccard,0);
const zeroes=math.parseCSV('src,dst,bytes,packets\nA,S,0,0\nB,S,0,0');
assert(!math.explainPair(zeroes,'A','B').similarities.some(f=>f.unit==='bytes'));
const model={method:'multiday_codebook_plus',model_version:'test-top-v1',dimensions:1024,input_sha256:'a'.repeat(64)};
const modelData={...data,raw:data,model,dataset:data.dataset.map((h,i)=>({...h,v:Array.from({length:1024},(_,j)=>Math.sin(i+j+1)),norm:0}))};
modelData.dataset.forEach(h=>h.norm=Math.hypot(...h.v));
const before=JSON.stringify(modelData.dataset), score=math.cosine(modelData.dataset[0],modelData.dataset[1]);
const learned=math.explainPair(modelData,'A','S');
assert.equal(learned.cosine,score);
assert.equal(learned.model.method,'multiday_codebook_plus');
assert.equal(learned.modelBlocks.length,3);
assert(Math.abs(learned.modelBlocks.reduce((sum,b)=>sum+b.contribution,0)-learned.cosine)<1e-12);
assert.equal(feature(learned,'sentBytes').a,100);
assert.equal(JSON.stringify(modelData.dataset),before); // explanations never rewrite model vectors
const vectorOnly=math.parseCSV('host_id,emb_0,emb_1\nA,1,0\nB,0,1');
assert.equal(math.explainPair(vectorOnly,'A','B').available,false);
assert.throws(()=>math.explainPair(data,'A','A'));
assert.throws(()=>math.explainPair(data,'A','unknown'));
assert.doesNotThrow(()=>JSON.stringify(learned));
console.log('Network evidence: counts, direction, missing data, distributions, symmetry, peers and historical 1024D vectors passed.');
const currentModel={method:'multiday_codebook',model_version:'multiday-codebook-v1',dimensions:896};
const currentData={...modelData,model:currentModel,dataset:modelData.dataset.map(h=>{
 const v=h.v.slice(0,896);return {...h,v,norm:Math.hypot(...v)};
})};
const currentBefore=JSON.stringify(currentData.dataset);
const currentReport=math.explainPair(currentData,'A','B');
assert.equal(currentReport.available,true);
assert.equal(currentReport.cosine,math.cosine(currentData.dataset.find(h=>h.id==='A'),currentData.dataset.find(h=>h.id==='B')));
assert.equal(currentReport.model.method,'multiday_codebook');
assert.equal(currentReport.modelBlocks,undefined); // Plus head names must never label the current leader.
assert.equal(JSON.stringify(currentData.dataset),currentBefore);
assert.equal(feature(currentReport,'receivedBytes').a,300);

async function checkUI(){
 const {JSDOM}=require('jsdom');
 const root=path.resolve(__dirname,'../..');
 const app=path.join(root,'app/operator/static');
 const dom=new JSDOM(fs.readFileSync(path.join(app,'index.html'),'utf8'),{runScripts:'outside-only',url:'http://127.0.0.1:8846/'}),w=dom.window,d=w.document;
 w.HTMLDialogElement.prototype.showModal=function(){this.open=true};w.HTMLDialogElement.prototype.close=function(){this.open=false};
 let blob,lastResult;w.URL.createObjectURL=b=>{blob=b;return'blob:report'};w.URL.revokeObjectURL=()=>{};w.HTMLAnchorElement.prototype.click=function(){};
 w.fetch=async(route,options)=>{
  if(route==='/api/inference/embeddings'){
   const raw=w.PTLab.parseCSV(JSON.parse(options.body).csv);
   const dataset=raw.dataset.map((h,i)=>{const v=Array.from({length:896},(_,j)=>Math.sin(i+j+1));return{id:h.id,v,norm:Math.hypot(...v)}});
   lastResult={dataset,provenance:currentModel,stats:{hosts:dataset.length,dimensions:896},kind:'vectors'};
   return{ok:true,json:async()=>lastResult};
  }
  return{ok:true,json:async()=>options?{id:'saved'}:[]};
 };
 w.eval(fs.readFileSync(path.join(root,'noomo-ui/lab/core.js'),'utf8'));
 w.eval(fs.readFileSync(path.join(app,'workflow.js'),'utf8'));w.eval(fs.readFileSync(path.join(app,'app.js'),'utf8'));
 await new Promise(setImmediate);
 const click=id=>d.getElementById(id).click();
 async function upload(csv){Object.defineProperty(d.getElementById('current-file'),'files',{configurable:true,value:[{name:'observed.csv',size:csv.length,text:async()=>csv}]});d.getElementById('current-file').dispatchEvent(new w.Event('change'));await new Promise(setImmediate);}
 async function exported(){const reader=new w.FileReader();return new Promise(resolve=>{reader.onload=()=>resolve(reader.result);reader.readAsText(blob)});}
 w.document.body.dataset.mlEnabled='true';
 await upload('src,dst,bytes,packets,resp_bytes,resp_packets,proto,dst_port,duration\nA,S,100,2,300,4,TCP,443,2\nB,S,100,2,300,4,TCP,443,2\nS,C,50,1,20,1,UDP,53,8');
 click('to-case');
 assert.equal(w.__corgState.state.model.method,'multiday_codebook');
 assert.deepEqual(plain(w.__corgState.state.dataset.map(h=>h.v)),plain(lastResult.dataset.map(h=>h.v)));
 const select=d.getElementById('compare-host');select.value='B';select.dispatchEvent(new w.Event('change'));
 const rendered=d.getElementById('network-evidence');
 assert.match(rendered.textContent,/В чём похожи/);assert.match(rendered.textContent,/Получено байт: 300 и 300/);
 assert.doesNotMatch(rendered.textContent,/Голова новых собеседников/);
 assert.match(rendered.textContent,/Общие значения: TCP/);
 assert.equal(rendered.querySelectorAll('script').length,0);
 click('export-case');const report=JSON.parse(await exported());
 assert.equal(report.model.method,'multiday_codebook');assert.equal(report.networkExplanation.b,'B');
 assert.equal(report.networkExplanation.contacts.jaccard,1);
 assert.equal(feature(report.networkExplanation,'receivedBytes').a,300);
 assert.equal(report.networkExplanation.modelBlocks,undefined);
 click('export-readable');const html=await exported();assert.match(html,/Сетевые сходства и различия/);assert.match(html,/multiday_codebook/);assert.match(html,/Порты назначения/);
 assert.equal(new JSDOM(html).window.document.querySelectorAll('script').length,0);
 select.value='C';select.dispatchEvent(new w.Event('change'));assert.match(rendered.textContent,/различие распределений 100/);
 click('export-case');assert.equal(JSON.parse(await exported()).networkExplanation.b,'C');
 // Raw vector imports do not gain fictitious traffic explanations or block names.
 await upload('host_id,emb_0,emb_1\nA,1,0\nB,0,1');click('to-case');
 assert.match(rendered.textContent,/только векторы/);assert.doesNotMatch(rendered.textContent,/Голова новых собеседников/);
 click('export-case');assert.equal(JSON.parse(await exported()).networkExplanation.available,false);
 // Port labels are inert text, including CSV cells that look like HTML.
 w.document.body.dataset.mlEnabled='false';
 await upload('src,dst,proto,dst_port,bytes\nA,S,TCP,<img src=x onerror=alert(1)>,10\nB,S,TCP,<img src=x onerror=alert(1)>,10');click('to-case');
 assert.equal(rendered.querySelectorAll('img,script').length,0);assert.match(rendered.textContent,/<img src=x/);
 w.close();console.log('Explanation UI: model inference preserved, pair switching, readable/JSON export, missing evidence and inert labels passed.');
}
async function checkRealSavedLeader(){
 if(!process.env.PT_CODEBOOK_SMOKE_OUT)return;
 const fixture=JSON.parse(fs.readFileSync(process.env.PT_CODEBOOK_SMOKE_OUT,'utf8'));
 const {JSDOM}=require('jsdom'),root=path.resolve(__dirname,'../..'),app=path.join(root,'app/operator/static');
 const dom=new JSDOM(fs.readFileSync(path.join(app,'index.html'),'utf8'),{runScripts:'outside-only',url:'http://localhost/'}),w=dom.window,d=w.document;
 w.HTMLDialogElement.prototype.showModal=function(){this.open=true};
 w.HTMLDialogElement.prototype.close=function(){this.open=false};
 w.fetch=async route=>({ok:true,json:async()=>route==='/api/workspaces'
  ?[{id:'real-leader',name:'Day 90'}]
  :{id:'real-leader',name:'Day 90',csv:fixture.csv,notes:{},sample:false,inferenceId:'actual-job',inference:fixture.result}});
 w.eval(fs.readFileSync(path.join(root,'noomo-ui/lab/core.js'),'utf8'));
 w.eval(fs.readFileSync(path.join(app,'workflow.js'),'utf8'));
 w.eval(fs.readFileSync(path.join(app,'app.js'),'utf8'));
 await new Promise(setImmediate);await new Promise(setImmediate);
 const state=w.__corgState.state;
 assert.equal(state.model.method,'multiday_codebook');
 assert.equal(state.stats.dimensions,896);
 for(const host of state.dataset)assert.deepEqual(plain(host.v),fixture.result.dataset.find(row=>row.id===host.id).v);
 d.getElementById('to-case').click();
 const report=w.PTLab.explainPair(state,state.dataset[0].id,state.dataset[1].id);
 assert.equal(report.available,true);
 assert.equal(report.modelBlocks,undefined);
 assert(report.features.length>=8);
 assert.match(d.getElementById('network-evidence').textContent,/В чём/);
 // Reconstruct response byte totals directly from the real CSV, independently of the explanation.
 const rows=fixture.csv.trim().split('\n').map(line=>line.split(',')),header=rows.shift();
 const idx=name=>header.indexOf(name),id=state.dataset[0].id;
 const received=rows.filter(row=>row[idx('src')]!==row[idx('dst')]).reduce((sum,row)=>sum+
  (row[idx('dst')]===id?Number(row[idx('bytes')]):0)+(row[idx('src')]===id?Number(row[idx('resp_bytes')]):0),0);
 assert.equal(feature(report,'receivedBytes').a,received);
 w.close();console.log('Real day-90 checkpoint: saved 896D leader vectors reopened unchanged; network evidence and response bytes verified.');
}
(async()=>{await checkUI();await checkRealSavedLeader()})().catch(error=>{console.error(error);process.exitCode=1});
