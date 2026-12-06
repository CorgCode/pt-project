window.__ptMainPages = [
  {id:"problem",kind:"device",title:"Понять, что происходит в сети",paragraphs:["В компании работают сотни устройств. По списку адресов трудно понять, кто чем занят.","Оператору SOC нужен контекст: как ведёт себя устройство и на кого оно похоже."]},
  {id:"problem",kind:"traffic",title:"Поведение видно по связям",paragraphs:["С кем устройство общается, какими сервисами пользуется, сколько данных передаёт и когда активно.","Мы собираем эти признаки в числовой профиль — компактное описание сетевого поведения."]},
  {id:"model",kind:"features",title:"От одного устройства — к похожим",paragraphs:["Вы выбираете компьютер. Сервис находит близкие профили и помогает сравнить окружение.","Роли устройств могут быть неизвестны: начинаем с того, что видно в сетевых данных."]},
  {id:"product",kind:"search",title:"Контекст для оператора SOC",paragraphs:["Кого проверить рядом с выбранным устройством? С кем оно обменивалось данными? Что общего у двух профилей?"],note:"Похожесть помогает исследовать сеть. Она не является вердиктом об атаке."},
  {id:"product",kind:"device",title:"Попробуйте на своих данных",paragraphs:["В рабочем месте можно загрузить CSV, найти похожие устройства и сравнить два периода.","Наблюдавшиеся контакты показаны отдельно от числовой похожести."],note:"Учебные данные отмечены. Ваш CSV обрабатывается локально."},
  {id:"demo"}
];
window.__ptConfigureOriginalText = function ({gsap,ScrollTrigger,layer,left,right,bottom}) {
  document.body.classList.add("pt-native-story");
  const start=2,stride=4,pages=window.__ptMainPages;
  const sceneDuration=25;
  const runway=document.querySelector(".home-page");
  if(runway)runway.style.setProperty("height","10500px","important");
  const footer=document.querySelector(".home-footer");
  if(footer&&!footer.classList.contains("pt-landing-footer")){
    footer.classList.add("pt-landing-footer");
    footer.replaceChildren(document.getElementById("pt-landing-footer-template").content.cloneNode(true));
  }
  ScrollTrigger.create({trigger:footer,start:"top 65%",onToggle:({isActive})=>{
    document.body.classList.toggle("pt-footer-visible",isActive);
  }});
  bottom.forEach(el=>{el.hidden=true;});
  const reduced=matchMedia("(prefers-reduced-motion: reduce)").matches;
  const blocks=[];
  let sequence,sceneScroll;
  const syncVisibility=()=>{
    const time=sequence?.time()||0;
    const active=time>0&&time<pages.length-1?Math.floor(time):-1;
    blocks.forEach((block,index)=>{
      block.hidden=index!==active;
      block.setAttribute("aria-hidden",String(index!==active));
    });
  };
  sequence=gsap.timeline({paused:true,onUpdate:syncVisibility});
  pages.slice(0,-1).forEach((page,index)=>{
    const block=index===0?left:index===1?right:(index%2?right:left).cloneNode(false);
    if(index>1)left.parentElement.append(block);
    block.classList.add("pt-product-copy");block.dataset.ptCopy=index;block.hidden=true;block.replaceChildren();
    const paragraph=document.createElement("p"),lines=[];
    [page.title,...page.paragraphs,...(page.note?[page.note]:[])].forEach((text,i)=>{
      const mask=document.createElement("span");mask.className="pt-copy-mask";
      const line=document.createElement("span");line.className=i===0?"pt-copy-line pt-copy-heading":i>page.paragraphs.length?"pt-copy-line pt-copy-note":"pt-copy-line";
      line.textContent=text;mask.append(line);paragraph.append(mask);lines.push(line);
    });block.append(paragraph);blocks.push(block);
    gsap.set(block,{opacity:1});
    gsap.set(lines,{yPercent:reduced?0:110,opacity:0});
    sequence.fromTo(lines,{yPercent:reduced?0:110,opacity:0},{yPercent:0,opacity:1,stagger:.04,duration:.24,ease:"power2.out",immediateRender:false},index+.04);
    sequence.to(lines,{yPercent:reduced?0:-25,opacity:0,stagger:.02,duration:.14,ease:"power1.in"},index+.78);
    sequence.to({}, {duration:.02},index+.98);
  });
  sequence.to({}, {duration:.42},pages.length-1-.02);
  syncVisibility();
  // Follow the same progress that positions the camera and animated meshes.
  window.__ptUpdateSceneProgress=(progress,trigger)=>{
    sceneScroll=trigger;
    sequence.time(Math.max(0,(progress*sceneDuration-start)/stride),false);
  };
  window.__ptNativeCopy={blocks,start,stride,sceneDuration,pages,sequence,syncVisibility};
  window.__ptGoChapter=id=>{
    const index=pages.findIndex(p=>p.id===id);if(index<0)return;
    if(index!==pages.length-1&&!sceneScroll)return;
    const progress=(start+(index+.4)*stride)/sceneDuration;
    const y=index===pages.length-1?footer:sceneScroll.start+progress*(sceneScroll.end-sceneScroll.start),smoother=gsap.core.globals().ScrollSmoother?.get();
    if(smoother)smoother.scrollTo(y,!reduced);else if(typeof y==="number")window.scrollTo({top:y,behavior:reduced?"instant":"smooth"});else y.scrollIntoView({behavior:reduced?"instant":"smooth"});
  };
  requestAnimationFrame(()=>ScrollTrigger.refresh());
};
