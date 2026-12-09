const {test, expect} = require('@playwright/test');
const fs = require('node:fs');
const path = require('node:path');
const observed = JSON.parse(fs.readFileSync(path.resolve(__dirname,'../../model/assets/examples/traffic-day90.json'),'utf8'));

for(const width of [375,1440]) test(`VPN explanation keeps the original paired outgoing traffic at ${width}px`, async ({page},testInfo)=>{
  await page.setViewportSize({width,height:1000});
  const errors=[];
  page.on('pageerror', error=>errors.push(error.message));
  await page.goto('/demo/');
  const root=page.locator('#model-attribution');
  await expect(root.locator('.pair-result')).toBeVisible();
  await page.locator('#model-example').selectOption('3');
  await expect(root.locator('.pair-title')).toHaveText('VPN → Comp915658');
  await expect(root.locator('.pair-takeaway')).toContainText('VPN ближе к Comp915658, чем к Comp216639');
  await expect(root.locator('.pair-takeaway')).toContainText('инфраструктура');
  await expect(root.locator('.pair-takeaway')).toContainText('веб');
  await expect(root.locator('.pair-contribution-legend')).toContainText('В пользу Comp915658');
  await expect(root.locator('.pair-contribution-legend')).toContainText('В пользу Comp216639');
  await expect(root.locator('.pair-contribution-axis span').nth(2)).toHaveText('0');
  await expect(root.locator('.pair-facts')).not.toContainText('Место соседа');
  await expect(root.locator('.pair-contribution-chart')).not.toContainText('Фон');
  await expect(root.locator('.pair-effect-row').first()).toContainText('Исходящий');
  for(const key of [0,1]) {
    const bar=root.locator(`.pair-effect-row[data-key="${key}"] .pair-effect-track i`);
    const ends=await bar.evaluate(node=>[parseFloat(node.style.left),parseFloat(node.style.width)]);
    expect(key===0?ends[0]:ends[0]+ends[1]).toBeCloseTo(50,8);
  }
  const selectedColor=await root.locator('.pair-preferred').first().evaluate(node=>getComputedStyle(node).backgroundColor);
  const trafficColor=await root.locator('.pair-track .pair-host-a').first().evaluate(node=>getComputedStyle(node).backgroundColor);
  expect(selectedColor).toBe(trafficColor);
  expect(selectedColor).toBe('rgb(130, 49, 254)');
  expect(await root.locator('.pair-track .pair-host-b').first().evaluate(node=>getComputedStyle(node).backgroundColor)).toBe('rgb(101, 109, 135)');
  await expect(root.getByLabel('Сгруппировать',{exact:true})).toBeVisible();
  await expect(root.locator('.pair-status')).toBeHidden();
  await expect(root.locator('#load-model-explanation,.pair-intro,.pair-groups-summary,.pair-hash,.pair-caption')).toHaveCount(0);
  const groupingBox=await root.locator('.pair-grouping').boundingBox();
  const pairBox=await root.locator('.pair-example').boundingBox();
  const resultBox=await root.locator('.pair-result').boundingBox();
  expect(groupingBox.y-pairBox.y-pairBox.height).toBeGreaterThanOrEqual(16);
  expect(resultBox.y-groupingBox.y-groupingBox.height).toBeGreaterThanOrEqual(24);
  const left=await root.locator('.pair-waterfall').boundingBox();
  const right=await root.locator('.pair-protocols').boundingBox();
  expect(width>1000?right.x-left.x-left.width:right.y-left.y-left.height).toBeGreaterThanOrEqual(24);
  const note=root.locator('.pair-effect-row[data-key="3"] .pair-support-note');
  await expect(note).toBeHidden();
  await root.getByRole('button',{name:'Мало записей: ↑ Исходящий · прочее',exact:true}).click();
  await root.getByRole('button',{name:'Нет записей устройства: ↓ Входящий · прочее',exact:true}).click();
  await expect(root.locator('.pair-effect-row[data-key="7"] .pair-support-note')).toContainText('У VPN 0 записей');
  await expect(root.locator('.pair-effect-row[data-key="7"] .pair-support-note')).toContainText('в фоне в среднем 41 запись');
  await root.getByRole('button',{name:'Нет записей устройства: ↓ Входящий · прочее',exact:true}).click();
  await expect(note).toContainText('У VPN 1 запись');
  await expect(note).toContainText('Устойчивость на других окнах и фонах не проверялась');
  await root.getByRole('button',{name:'Мало записей: ↑ Исходящий · прочее',exact:true}).click();
  await expect(root.locator('.pair-protocol-legend span')).toHaveText(['VPN','Comp915658']);
  await expect(root.getByLabel('Направление трафика')).toHaveCount(0);
  await expect(root.locator('.pair-protocol-row')).toHaveCount(3);
  const keys=await root.locator('.pair-protocol-row').evaluateAll(rows=>rows.map(row=>Number(row.dataset.key)));
  for(const key of keys) for(const [i,host] of ['VPN','Comp915658'].entries())
    await expect(root.locator(`.pair-protocol-row[data-key="${key}"] .pair-protocol-line`).nth(i))
      .toHaveAttribute('aria-label',`${host}: ${new Intl.NumberFormat('ru',{maximumFractionDigits:0}).format(observed.groupings.service[host][key].flows)}`);
  await root.locator('.pair-result').screenshot({path:testInfo.outputPath('vpn-explanation.png'),style:'header,header *,.skip-link{visibility:hidden!important}'});
  expect(keys.every(key=>key<4)).toBe(true);
  await root.locator('.pair-method summary').click();
  await expect(root.locator('.pair-method')).toContainText('Базовый отрыв');
  await expect(root.locator('.pair-method')).toContainText('не значение сетевого признака');
  for(const removed of ['В расчёте 7 непустых групп','Расчёт выполнен заранее','SHAP показывает вклад групп',
    'Онлайн-разбор принимает полный NetFlow','Разобрать реальную пару LANL','Наблюдаемые значения для сравнения',
    'При замене группы меняются записи целиком','multiday_codebook ·','Checkpoint SHA-256:',
    'Показан иллюстративный срез','Вклады усреднены по фоновым устройствам','Точный групповой SHAP',
    'нулевой вклад непустой группы сохраняется'])
    await expect(root).not.toContainText(removed);
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  expect(errors).toEqual([]);
});
