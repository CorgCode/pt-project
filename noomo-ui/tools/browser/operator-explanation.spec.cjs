const {test, expect} = require('@playwright/test');
const fs = require('node:fs');
const path = require('node:path');
const observed = JSON.parse(fs.readFileSync(path.resolve(__dirname,'../../model/assets/examples/traffic-day90.json'),'utf8'));

for(const width of [375,1440]) test(`VPN explanation names both neighbors and compares real traffic at ${width}px`, async ({page},testInfo)=>{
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
  const trafficColor=await root.locator('.pair-track .pair-host-b').first().evaluate(node=>getComputedStyle(node).backgroundColor);
  expect(selectedColor).toBe(trafficColor);
  expect(selectedColor).toBe('rgb(130, 49, 254)');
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
  await expect(root.locator('.pair-protocol-legend span')).toHaveText(['VPN','Comp915658','Comp216639']);
  await expect(root.locator('.pair-protocol-row[data-key="7"]')).toContainText('↓ Входящий · прочее');
  const keys=await root.locator('.pair-protocol-row').evaluateAll(rows=>rows.map(row=>Number(row.dataset.key)));
  for(const key of keys) for(const [i,host] of ['VPN','Comp915658','Comp216639'].entries())
    await expect(root.locator(`.pair-protocol-row[data-key="${key}"] .pair-protocol-line`).nth(i))
      .toHaveAttribute('aria-label',`${host}: ${new Intl.NumberFormat('ru',{maximumFractionDigits:0}).format(observed.groupings.service[host][key].flows)}`);
  await root.locator('.pair-result').screenshot({path:testInfo.outputPath('vpn-explanation.png'),style:'header,header *,.skip-link{visibility:hidden!important}'});
  await root.getByLabel('Направление трафика').selectOption('incoming');
  expect(await root.locator('.pair-protocol-row').evaluateAll(rows=>rows.every(row=>Number(row.dataset.key)>=4))).toBe(true);
  await root.getByLabel('Направление трафика').selectOption('outgoing');
  expect(await root.locator('.pair-protocol-row').evaluateAll(rows=>rows.every(row=>Number(row.dataset.key)<4))).toBe(true);
  await root.locator('.pair-method summary').click();
  await expect(root.locator('.pair-method')).toContainText('Базовый отрыв');
  await expect(root.locator('.pair-method')).toContainText('не значение сетевого признака');
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  expect(errors).toEqual([]);
});
