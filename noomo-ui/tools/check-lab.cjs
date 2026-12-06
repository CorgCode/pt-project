// Exercise the new ordinary workbench with real CSV/math and DOM interactions.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom'),root=path.resolve(__dirname,'..');
async function check(){
 const html=fs.readFileSync(path.join(root,'lab/index.html'),'utf8');
 const dom=new JSDOM(html,{runScripts:'outside-only',pretendToBeVisual:true,url:'http://localhost/lab/'}),w=dom.window,d=w.document;
 w.matchMedia=()=>({matches:true});w.innerWidth=1440;
 const charts=[];w.Chart=class{static defaults={font:{}};constructor(canvas,config){assert(canvas.isConnected);this.data=config.data;this.options=config.options;this.type=config.type;charts.push(this);}update(){}};
 const run=file=>w.eval(fs.readFileSync(path.join(root,file),'utf8'));
 run('product-data.js');run('lab/core.js');run('lab/lab.js');
 assert.equal(d.documentElement.lang,'ru');assert.equal(charts.length,1);assert.equal(w.__ptLabState.dataset.length,11);assert.equal(w.__ptLabState.kind,'flows');
 assert.equal(d.querySelectorAll('#neighbor-network [role=button]').length,6);
 assert(!d.getElementById('hero-map'));assert(!d.getElementById('profile-fingerprint'));assert(!d.getElementById('lab-neighbors-chart'));
 const canvas=d.getElementById('neighbor-network'),box=()=>canvas.getAttribute('viewBox').split(' ').map(Number);
 const initialSpan=box()[2];d.getElementById('zoom-in').click();assert(box()[2]<initialSpan);d.getElementById('reset-map').click();assert.equal(box()[2],initialSpan);
 const before=box()[0];canvas.dispatchEvent(new w.MouseEvent('pointerdown',{button:0,clientX:10,clientY:20}));canvas.dispatchEvent(new w.MouseEvent('pointermove',{clientX:60,clientY:20}));canvas.dispatchEvent(new w.MouseEvent('pointerup'));assert(box()[0]<before);
 canvas.dispatchEvent(new w.MouseEvent('pointerdown',{button:0,clientX:10,clientY:20}));canvas.dispatchEvent(new w.MouseEvent('pointerup'));d.getElementById('reset-map').click();


 assert(!d.querySelector('script[src*="three"],script[src*="pt-page"],iframe'),'no rejected 3D shell');
 for(const el of d.querySelectorAll('script[src],link[href],img[src],audio[src]')){const url=el.getAttribute('src')||el.getAttribute('href');assert(fs.statSync(path.join(root,url.split('?')[0])).size>0,url);}
 const ids=[...d.querySelectorAll('[id]')].map(x=>x.id);assert.equal(ids.length,new Set(ids).size);
 const first=w.__ptLabState.selected.id;d.querySelector('#lab-neighbor-buttons button').click();assert.notEqual(w.__ptLabState.selected.id,first);
 assert.equal(charts[0].data.datasets[0].data[0],w.__ptLabState.selected.v[0]);
 const next=w.__ptLabState.near[1].host.id;d.getElementById('compare-host').value=next;d.getElementById('compare-host').dispatchEvent(new w.Event('change'));assert.equal(w.__ptLabState.comparator.id,next);
 const target=w.__ptLabState.near[0].host.id;d.querySelector('#neighbor-network .clear-node:not(.is-selected)').dispatchEvent(new w.MouseEvent('click',{bubbles:true}));assert.equal(w.__ptLabState.selected.id,target);
 const keyboardTarget=w.__ptLabState.near[0].host.id;d.querySelector('#neighbor-network .clear-node:not(.is-selected)').dispatchEvent(new w.KeyboardEvent('keydown',{key:'Enter',bubbles:true}));assert.equal(w.__ptLabState.selected.id,keyboardTarget);
 const k=d.getElementById('group-count');k.value='2';k.dispatchEvent(new w.Event('change'));assert(w.__ptLabState.groups.every(x=>x<2));
 d.querySelector('[data-preset=small]').click();assert.equal(w.__ptLabState.dataset.length,24);d.querySelector('[data-preset=project]').click();assert.equal(w.__ptLabState.dataset.length,300);assert.equal(d.querySelectorAll('.directory-row').length,20);d.getElementById('show-more-hosts').click();assert.equal(d.querySelectorAll('.directory-row').length,40);
 async function upload(text,name='mine.csv',size=text.length){Object.defineProperty(d.getElementById('csv-file'),'files',{configurable:true,value:[{name,size,text:async()=>text}]});d.getElementById('csv-file').dispatchEvent(new w.Event('change'));await new Promise(setImmediate);}
 await upload('host_id,emb_0,emb_1\na,1,0\nb,1,1\nc,0,1');assert.equal(d.getElementById('view-traffic').disabled,true);assert.equal(w.__ptLabState.dataset.length,3);assert.equal(w.__ptLabState.selected.id,'a');assert(Math.abs(w.__ptLabState.near[0].score-Math.SQRT1_2)<1e-12);
assert.equal(d.querySelectorAll('#neighbor-network [role=button]').length,3);
 await upload('host_id,emb_0\na,bad\nb,1');assert.equal(w.__ptLabState.dataset.length,3);assert.equal(d.getElementById('lab-status').dataset.error,'true');
 await upload('anything','large.csv',4*1024*1024);assert.match(d.getElementById('lab-status').textContent,/слишком большой/);
 const header='host_id,'+Array.from({length:1024},(_,i)=>'emb_'+i).join(',');await upload(header+'\na,'+Array(1024).fill(1).join(',')+'\nb,'+Array(1024).fill(2).join(','));assert.equal(w.__ptLabState.stats.dimensions,1024);assert(Math.abs(w.__ptLabState.near[0].score-1)<1e-12);assert.equal(d.getElementById('lab-features-chart').closest('figure').hidden,true);
 for(const csv of ['host_id,emb_0\na,0\nb,1','host_id,emb_0\na,1\na,2','host_id,emb_1\na,1\nb,2','src,dst,bytes\na,b,-1','src,dst\n"broken,b','host_id,emb_0\na,Infinity\nb,1'])assert.throws(()=>w.PTLab.parseCSV(csv));
 assert.equal(w.PTLab.parseCSV('src,dst\n'+'a,b\n'.repeat(10000)).stats.flows,10000);assert.throws(()=>w.PTLab.parseCSV('src,dst\n'+'a,b\n'.repeat(10001)));assert.throws(()=>w.PTLab.parseCSV('src,dst,bytes\na,b,1e308\na,b,1e308'));
 const parsed=w.PTLab.parseCSV('\uFEFFhost_id;emb_0;emb_1\n"a;one";1;0\nb;0;1');assert.equal(parsed.dataset[0].id,'a;one');
 const grouping=[{id:'a',v:[1,0],norm:1},{id:'b',v:[.99,.01],norm:Math.hypot(.99,.01)},{id:'c',v:[0,1],norm:1},{id:'d',v:[.01,.99],norm:Math.hypot(.01,.99)}];const groups=w.PTLab.group(grouping,2);assert.equal(groups[0],groups[1]);assert.equal(groups[2],groups[3]);assert.notEqual(groups[0],groups[2]);assert.deepEqual(groups,w.PTLab.group(grouping,2));assert.deepEqual(groups,w.PTLab.group([...grouping].reverse(),2).reverse());
 w.innerWidth=375;w.dispatchEvent(new w.Event('resize'));assert.equal(d.getElementById('neighbor-network').getAttribute('viewBox'),'0 0 360 790');
 await upload('host_id,emb_0,emb_1\n"<img src=x>",1,0\nb,0,1');assert(!d.querySelector('#selected-name img'));assert.equal(d.getElementById('selected-name').textContent,'<img src=x>');
 await upload('src,dst,bytes,packets\na,b,100,1\na,b,200,2\nb,c,50,1');
 assert.equal(w.__ptLabState.selected.activity.outgoing,2);assert.equal(w.__ptLabState.selected.activity.sentBytes,300);
 d.getElementById('view-traffic').click();assert.equal(d.getElementById('view-traffic').getAttribute('aria-pressed'),'true');assert.equal(d.querySelectorAll('#neighbor-network .clear-node').length,2);assert.equal(d.querySelector('#neighbor-network .edge-score').textContent,'2');
 d.getElementById('host-search').value='b';d.getElementById('host-search').dispatchEvent(new w.Event('input'));assert.equal(d.querySelectorAll('.directory-row').length,1);assert.equal(d.querySelector('.directory-row strong').textContent,'b');
 d.querySelector('.directory-row .directory-actions button:last-child').click();assert.equal(w.__ptLabState.comparator.id,'b');
 d.getElementById('host-search').value='not-present';d.getElementById('host-search').dispatchEvent(new w.Event('input'));assert.equal(d.querySelectorAll('.directory-row').length,0);
 d.getElementById('host-search').value='';d.getElementById('host-search').dispatchEvent(new w.Event('input'));
 let blob;w.URL.createObjectURL=b=>{blob=b;return 'blob:local';};w.URL.revokeObjectURL=()=>{};const nativeAnchorClick=w.HTMLAnchorElement.prototype.click;w.HTMLAnchorElement.prototype.click=function(){};d.getElementById('export-neighbors').click();assert(blob);
 const csv=await new Promise(resolve=>{const r=new w.FileReader();r.onload=()=>resolve(r.result);r.readAsText(blob);});assert.match(csv,/source_host,neighbor_host,cosine_similarity/);assert.equal(csv.split('\n').length,3);
 d.getElementById('export-report').click();const reportHTML=await new Promise(resolve=>{const reader=new w.FileReader();reader.onload=()=>resolve(reader.result);reader.readAsText(blob);});const report=new JSDOM(reportHTML).window.document;assert(report.querySelector('svg'));assert.equal(report.querySelectorAll('script').length,0);assert.match(report.querySelector('h1').textContent,/Разбор устройства/);assert.match(report.body.textContent,/Результат не получен запуском/);
 d.getElementById('view-similar').click();assert.equal(d.querySelectorAll('#neighbor-network .clear-node').length,3);assert.equal(d.getElementById('network-status').hidden,true);
 w.HTMLAnchorElement.prototype.click=nativeAnchorClick;
 assert.equal(d.querySelectorAll('.lab-intro-copy p').length,1);
 assert.equal(d.querySelectorAll('a[href="/model/"]').length,1);
 assert(!d.querySelector('.lab-boundary'));
 assert.equal(d.querySelectorAll('a[href="/lab/workspace/"]').length,0);
 assert.equal(d.querySelectorAll('#soc-scenarios a').length,4);
 assert(!d.querySelector('.lab-entry,.fingerprint-details,.soc-limit,.pt-site-journey'));
 assert(d.getElementById('soc-overview'));assert.equal(d.querySelectorAll('[data-soc-task]').length,4);
 d.querySelector('[data-soc-task=traffic]').click();assert.equal(d.getElementById('view-traffic').getAttribute('aria-pressed'),'true');
 d.querySelector('[data-soc-task=understand]').click();assert.equal(d.getElementById('view-similar').getAttribute('aria-pressed'),'true');
 d.querySelector('[data-soc-task=changes]').click();assert.match(d.getElementById('soc-task-status').textContent,/первый и второй/);
 d.querySelector('[data-soc-task=compare]').click();assert.equal(w.__ptLabState.comparator.id,w.__ptLabState.near[0].host.id);
 await upload('src,dst,bytes,packets\na,c,100,1\nb,c,100,1');assert.equal(d.querySelectorAll('#shared-contact-buttons button').length,1);assert.match(d.getElementById('soc-pair-context').textContent,/Общих собеседников в этом файле: 1/);
 const traffic=d.getElementById('pair-traffic');
 assert.match(traffic.textContent,/100 \/ 100 байт/);assert.doesNotMatch(traffic.textContent,/порты|протоколы/);
 d.querySelector('#shared-contact-buttons button').click();assert.equal(w.__ptLabState.selected.id,'c');assert.equal(d.getElementById('view-traffic').getAttribute('aria-pressed'),'true');
 await upload('src,dst,dst_port,proto\na,c,443,tcp\nb,c,443,TCP\nc,a,53,UDP\nc,b,53,UDP');
 assert.match(traffic.children[0].textContent,/443.*TCP/);
 assert.match(traffic.children[1].textContent,/53.*UDP/);
 assert.doesNotMatch(traffic.textContent,/байт|пакетов/);
 await upload('host_id,emb_0,emb_1\na,1,0\nb,0,1');d.querySelector('[data-soc-task=traffic]').click();assert.equal(w.__ptLabState.kind,'vectors');assert.match(d.getElementById('soc-task-status').textContent,/нужен журнал/);
 assert(traffic.hidden);assert.equal(traffic.children.length,0);
 let release;const pending=new Promise(resolve=>release=resolve);Object.defineProperty(d.getElementById('csv-file'),'files',{configurable:true,value:[{name:'late.csv',size:80,text:()=>pending}]});d.getElementById('csv-file').dispatchEvent(new w.Event('change'));
 d.querySelector('[data-preset=flows]').click();release('host_id,emb_0\na,1\nb,2');await new Promise(setImmediate);assert.equal(w.__ptLabState.kind,'flows');assert.equal(w.__ptLabState.dataset.length,11);
 dom.window.close();console.log('PASS: /lab/ live selection, clickable labeled SVG, observed traffic, search/export, one feature chart, zoom/pan, deterministic grouping, CSV imports/errors/1024D, safe rendering and responsive neighborhood');
}
module.exports=check;if(require.main===module)check().catch(e=>{console.error(e);process.exitCode=1;});
