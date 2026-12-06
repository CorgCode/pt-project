// Verify that the landing uses the original component and a fresh compiled module graph.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),{JSDOM}=require('jsdom');
const root=path.resolve(__dirname,'..'),html=fs.readFileSync(path.join(root,'index.html'),'utf8');
const dom=new JSDOM(html,{runScripts:'outside-only',pretendToBeVisual:true,url:'http://127.0.0.1:8845/'}),w=dom.window,d=w.document;
assert(!d.querySelector('script[src^="/pt-world.js"],script[src^="/pt-story.js"]'),'replacement cards and tour are not booted on the landing');
const imports=JSON.parse(d.querySelector('script[type=importmap]').textContent).imports;
for(const file of fs.readdirSync(path.join(root,'_nuxt')).filter(f=>f.endsWith('.js'))){assert(imports['/_nuxt/'+file]?.includes('?pt-build=native-'),'compiled modules all get fresh URLs');}
const builds=new Set(Object.values(imports).map(url=>new URL(url,'http://127.0.0.1').search));
assert.equal(builds.size,1,'scene and captions must load one consistent compiled module graph');
assert(d.querySelector('script[type=module][src^="/pt-home-entry.js"]'),'the accessible entry starts the scene');
const entry=fs.readFileSync(path.join(root,'pt-home-entry.js'),'utf8');
assert(entry.includes(imports['/_nuxt/iNjJ8EkR.js']),'the scene URL uses the same build identity');
w.matchMedia=()=>({matches:false});
global.window=w;global.document=d;global.getComputedStyle=w.getComputedStyle.bind(w);
const realGsap=require("gsap").gsap;
w.eval(fs.readFileSync(path.join(root,'pt-main-content.js'),'utf8'));
let options,footerTrigger;
const gsap={set:realGsap.set,core:{globals:()=>({})},timeline:config=>{options=config;return realGsap.timeline({paused:true,onUpdate:config.onUpdate});}};
const layer=d.querySelector('.scene-texts'),left=layer.querySelector('.left-text'),right=layer.querySelector('.right-text');
w.__ptConfigureOriginalText({gsap,ScrollTrigger:{refresh(){},create(config){footerTrigger=config;}},layer,left,right,bottom:[...layer.querySelectorAll('.bottom-text')]});
const {blocks,sequence}=w.__ptNativeCopy;
assert.equal(blocks.length,5);assert.equal(layer.querySelectorAll('.pt-product-copy').length,5);
assert.equal(d.querySelectorAll('.pt-main-copy,.pt-world-ui,.pt-story-panel').length,0,'no added text layer or cards');
assert.equal(options.paused,true,'captions follow the scene instead of an independent ScrollTrigger');
assert.equal(options.scrollTrigger,undefined);
for(const progress of [0,.08,.2,.4,.7,1,.65,0]){
 w.__ptUpdateSceneProgress(progress,{start:0,end:9500});
 assert(Math.abs(sequence.time()-Math.max(0,Math.min(sequence.duration(),(progress*25-2)/4)))<1e-8);
}
assert(Math.abs(sequence.duration()-5.4)<1e-8,'last chapter ends just after its text appears');
function visibleAt(time){sequence.time(time,false);w.__ptNativeCopy.syncVisibility();const visible=blocks.filter(b=>!b.hidden);assert(visible.length<=1,`overlap at ${time}`);return visible;}
for(let i=0;i<=600;i++){const time=i/100,visible=visibleAt(time);if(time>0&&time<5)assert.equal(visible[0],blocks[Math.floor(time)]);else assert.equal(visible.length,0);}
for(let i=600;i>=0;i--)visibleAt(i/100);
for(const time of [5.8,.2,3.99,4.01,1.9,.01,0])visibleAt(time);
visibleAt(5.2);assert.equal(blocks.filter(b=>!b.hidden).length,0,'final spheres have no overlaid caption');
const footer=d.querySelector('.pt-landing-footer');
assert(footer.querySelector('a[href="/lab/"]'));assert(footer.querySelector('a[href="/model/"]'));
assert.equal(footer.querySelector('h2').textContent,'Откройте рабочее пространство');
assert(!d.querySelector('.pt-end-actions'),'no floating pills');
footerTrigger.onToggle({isActive:true});assert(d.body.classList.contains('pt-footer-visible'));
footerTrigger.onToggle({isActive:false});assert(!d.body.classList.contains('pt-footer-visible'));
visibleAt(.05);const firstLine=blocks[0].querySelector('.pt-copy-line'),earlyY=realGsap.getProperty(firstLine,'yPercent');
visibleAt(.35);assert(realGsap.getProperty(firstLine,'yPercent')<earlyY,'actual GSAP transform moves text from bottom to top');
assert.equal(parseFloat(d.querySelector('.home-page').style.height),10500,'runway matches the original 3D animation');
sequence.kill();realGsap.ticker.sleep();
const sceneCode=fs.readFileSync(path.join(root,'_nuxt/DkR7Kq9H.js'),'utf8');assert(sceneCode.includes(';lo=40,co='));assert(sceneCode.includes('window.__ptConfigureOriginalText({gsap:V,ScrollTrigger:De'));
for(const file of ['models/Sphere_footer_baked.glb','textures/cross.jpg'])assert(fs.statSync(path.join(root,file)).size>0);
dom.window.close();console.log('PASS: actual GSAP playback forward/backward/jumps, at most one visible chapter across 1200 positions, upward transforms, original scene and fresh module URLs');
