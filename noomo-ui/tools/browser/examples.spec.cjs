const {test, expect} = require('@playwright/test');
const fs = require('node:fs');
const path = require('node:path');
const catalogue = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../model/assets/examples/index.json'), 'utf8'));

test('all real examples switch both schemes and modes with the same site cluster labels', async ({page}) => {
  test.setTimeout(180000);
  const errors = [], api = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', request => {if(new URL(request.url()).pathname.startsWith('/api/'))api.push(request.url());});
  await page.goto('/demo/');
  const root = page.locator('#model-attribution');
  await expect(root.locator('.pair-result')).toBeVisible();
  for (const entry of catalogue.examples) {
    await page.getByLabel('Сохранённая пара', {exact:true}).selectOption(entry.id);
    await expect(root.locator('.pair-title')).toHaveText(entry.label);
    for (const scheme of ['protocol', 'service']) {
      await root.getByLabel('Группировка для SHAP', {exact:true}).selectOption(scheme);
      await expect(root.locator('.pair-result')).toBeVisible();
      await expect(root.locator('.pair-protocols h3')).toContainText(scheme==='service'?'сервисам':'протоколам');
      for(const mode of ['pair_distance', 'nearest_margin']) {
        await root.getByLabel('Величина для SHAP-объяснения').selectOption(mode);
        await expect(root.getByRole('figure')).toHaveAttribute('aria-label', /SHAP: вклады от нуля/);
      }
      const download = page.waitForEvent('download');
      await root.locator('.pair-save').click();
      const json = JSON.parse(fs.readFileSync(await (await download).path(), 'utf8'));
      expect(json.calculation.status).toBe('REAL');
      expect(json.calculation.input_records).toBe(10000);
      expect(json.population).toHaveLength(118);
      expect(json.background_size).toBe(5);
      expect(json.grouping).toBe(scheme);
      const actual = await page.evaluate(({a,b}) => {
        const state=window.__ptLabState;
        return [a,b].map(id=>state.groups[state.dataset.findIndex(host=>host.id===id)]+1);
      }, entry);
      expect(actual).toEqual(json.example.clusters);
      for(const output of Object.values(json.outputs))
        expect(Math.abs(output.base_value+output.contributions.reduce((s,x)=>s+x.value,0)-output.value)).toBeLessThan(1e-8);
    }
  }
  const downloaded = page.waitForEvent('download');
  await page.locator('#download-sample').click();
  const text = fs.readFileSync(await (await downloaded).path(), 'utf8');
  expect(text.trim().split(/\r?\n/)).toHaveLength(10001);
  expect(text).toContain('EnterpriseAppServer');
  expect(api).toEqual([]);
  expect(errors).toEqual([]);
});
