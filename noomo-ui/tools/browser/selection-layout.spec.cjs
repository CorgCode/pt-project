const {test, expect} = require('@playwright/test');

for (const width of [375, 1440]) test(`selectors stay compact and keep the reading position at ${width}px`, async ({page}) => {
  await page.setViewportSize({width, height:900});
  await page.emulateMedia({reducedMotion:'no-preference'});
  await page.goto('/demo/');
  const root=page.locator('#model-attribution');
  await expect(root.locator('.pair-result')).toBeVisible();
  await page.evaluate(()=>document.fonts.ready);
  await page.route('**/model/assets/examples/02-protocol.json', async route=>{
    await new Promise(resolve=>setTimeout(resolve,150));
    await route.continue();
  });
  for(const id of ['lab-host', 'compare-host', 'model-example']) {
    const box=await page.locator('#'+id).boundingBox();
    expect.soft(box.width).toBeLessThanOrEqual(id==='model-example'?440:280);
  }
  async function change(id, value, ready) {
    const field=page.locator(id);
    await field.evaluate(node=>window.scrollTo({top:scrollY+node.getBoundingClientRect().top-180,behavior:'instant'}));
    await field.focus();
    const before=await page.evaluate(()=>scrollY);
    await field.selectOption(value);
    await ready();
    await expect(root).not.toHaveAttribute('aria-busy','true');
    await page.waitForTimeout(500);
    const after=await page.evaluate(()=>scrollY);
    expect(Math.abs(after-before), `${id} scrolled from ${before} to ${after}`).toBeLessThanOrEqual(4);
  }
  await change('#model-example', '2', ()=>expect(root.locator('.pair-title')).toHaveText('ActiveDirectory → Comp275646'));
  await expect(root.locator('.pair-save')).toBeEnabled();
  await change('.pair-grouping select', 'protocol', ()=>expect(root.locator('.pair-protocols h3')).toHaveText('Исходящий трафик по протоколам'));
  await change('.pair-grouping select', 'service', ()=>expect(root.locator('.pair-protocols h3')).toHaveText('Исходящий трафик по сервисам'));
  await change('.pair-measure select', 'pair_distance', ()=>expect(root.locator('.pair-caption')).toContainText('Расстояние ='));
  await change('.pair-measure select', 'nearest_margin', ()=>expect(root.locator('.pair-caption')).toContainText('Объясняется cos('));
  await change('.pair-protocols select', 'sent_bytes', ()=>expect(root.locator('.pair-protocols select')).toHaveValue('sent_bytes'));
  await change('#compare-host', 'Comp576031', ()=>expect(root.locator('.pair-result')).toBeHidden());
  await change('#lab-host', 'VPN', ()=>expect(page.locator('#selected-name')).toHaveText('VPN'));
  for(const [host, action] of [['Comp121569', 'Исследовать ↗'], ['Comp847702', 'Сравнить']]) {
    await page.locator('#host-search').fill(host);
    const button=page.locator('#host-directory').getByRole('button',{name:action,exact:true});
    await button.evaluate(node=>window.scrollTo({top:scrollY+node.getBoundingClientRect().top-180,behavior:'instant'}));
    const before=await page.evaluate(()=>scrollY);
    await button.click();
    await page.waitForTimeout(500);
    expect(Math.abs(await page.evaluate(()=>scrollY)-before)).toBeLessThanOrEqual(4);
    await expect(page.locator(action==='Сравнить'?'#compare-host':'#lab-host')).toHaveValue(host);
  }
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
});
