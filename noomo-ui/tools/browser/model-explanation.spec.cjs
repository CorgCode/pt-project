const { test, expect } = require('@playwright/test');
const fs = require('node:fs');
const path = require('node:path');
const real = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../model/assets/leader-day90-pair.json'), 'utf8'));

for (const width of [375, 1440]) test(`real model SHAP and protocol comparison at ${width}px`, async ({ page }) => {
  await page.setViewportSize({ width, height: 900 });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto('/demo/');
  const root = page.locator('#model-attribution');
  // The actual model example opens by default; no manual switch from synthetic data.
  await expect(page.locator('#lab-summary')).toContainText('координат эмбеддинга');
  await expect(root.getByRole('heading', { name: `${real.a} → ${real.b}` })).toBeVisible();
  await expect(page.locator('#lab-status')).toBeHidden();
  await expect(page.locator('#dataset-description, .pair-provenance')).toHaveCount(0);
  await expect(root.locator('.pair-groups-summary')).toContainText('5 непустых групп');
  await expect(root.locator('.pair-protocol-row')).toHaveCount(2);
  const downloadGap = await page.locator('#download-sample').evaluate(node =>
    node.getBoundingClientRect().top - document.querySelector('#lab-summary').getBoundingClientRect().bottom);
  expect(downloadGap).toBeGreaterThanOrEqual(24);
  await expect(root.getByRole('img')).toHaveAttribute('aria-label', /0,0025/);
  await root.getByLabel('Величина для SHAP-объяснения').selectOption('pair_distance');
  await expect(root).toContainText('1 из 117');
  await expect(root.getByRole('img')).toHaveAttribute('aria-label', /0,5847/);
  await expect(root).toContainText('265');
  await expect(root).toContainText('сближает');
  await expect(root).toContainText('разводит');
  await expect(root).toContainText(/1\s?455/);
  const axisSize = await root.locator('.pair-axis').first().evaluate(node =>
    parseFloat(getComputedStyle(node).fontSize) * node.getScreenCTM().a);
  expect(axisSize).toBeGreaterThanOrEqual(11);
  await root.getByLabel('Показатель исходящего трафика').selectOption('sent_bytes');
  await expect(root.getByLabel('Показатель исходящего трафика')).toHaveValue('sent_bytes');
  await expect(page.locator('.lab-comparison')).toHaveClass(/model-based/);
  await expect(page.locator('#lab-features-chart')).toBeHidden();
  const state = await page.evaluate(() => ({
    model: window.__ptLabState.model.method,
    selected: window.__ptLabState.selected.id,
    vector: window.__ptLabState.selected.v,
  }));
  expect(state.model).toBe('multiday_codebook');
  expect(state.selected).toBe(real.a);
  expect(state.vector).toEqual(real.embeddings.find(row => row.id === real.a).v);
  await root.getByLabel('Величина для SHAP-объяснения').selectOption('nearest_margin');
  await expect(root.getByRole('img')).toHaveAttribute('aria-label', /0,0025/);
  await expect(root).toContainText(real.runner);
  const download = page.waitForEvent('download');
  await root.getByRole('button', { name: /Сохранить объяснение JSON/ }).click();
  const artifact = await download;
  const saved = JSON.parse(fs.readFileSync(await artifact.path(), 'utf8'));
  expect(saved.sha256).toBe(real.sha256);
  expect(saved.outputs.nearest_margin.value).toBe(real.outputs.nearest_margin.value);
  await page.getByLabel('Второе устройство для сравнения').selectOption(real.runner);
  await expect(root.locator('.pair-result')).toBeHidden();
  await expect(root).toContainText('нет сохранённого SHAP');
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
  expect(overflow).toBe(false);
  expect(errors).toEqual([]);
});

test('invalid SHAP values produce an error instead of a convincing plot', async ({ page }) => {
  const damaged = structuredClone(real);
  damaged.outputs.pair_cosine.contributions[0].value += 1;
  await page.route('**/model/assets/leader-day90-pair.json', route => route.fulfill({ json: damaged }));
  await page.goto('/demo/');
  await page.locator('#load-model-explanation').click();
  await expect(page.locator('#model-attribution [role="status"]')).toContainText('не складываются');
  await expect(page.locator('#model-attribution .pair-result')).toBeHidden();
});

for (const width of [375, 1440]) test(`concise lab keeps navigation and comparison usable at ${width}px`, async ({ page }, testInfo) => {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.setViewportSize({ width, height: 900 });
  await page.goto('/demo/');
  await expect(page.locator('.lab-intro-copy p')).toHaveCount(1);
  await expect(page.getByRole('link', { name: 'Открыть пример', exact: false })).toBeInViewport();
  await expect(page.locator('#lab-neighbors-chart, #profile-fingerprint, .lab-entry')).toHaveCount(0);
  await expect(page.locator('.lab-boundary')).toHaveCount(0);
  await page.screenshot({ path: testInfo.outputPath('lab-intro.png') });
  await expect(page.locator('#model-attribution .pair-result')).toBeVisible();
  const gap = await page.locator('#group-summary').evaluate(node => parseFloat(getComputedStyle(node).paddingTop));
  expect(gap).toBeGreaterThanOrEqual(24);
  await page.locator('[data-preset=flows]').click();
  const nav = page.getByRole('navigation', { name: 'Разделы лаборатории' });
  await nav.getByRole('link', { name: 'Контакты', exact: true }).click();
  await expect(page.locator('#view-traffic')).toHaveAttribute('aria-pressed', 'true');
  await nav.getByRole('link', { name: 'Сравнение', exact: true }).click();
  await expect(page.locator('#compare-title')).toBeInViewport();
  await expect(page.locator('#lab-features-chart')).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('lab-comparison.png') });
  await nav.getByRole('link', { name: 'Изменения', exact: true }).click();
  await expect(page.locator('#changes h2')).toBeInViewport();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  expect(errors).toEqual([]);
});

test('occupied groups remain in the composition table even when SHAP is zero', async ({ page }) => {
  const data = structuredClone(real);
  for (const output of Object.values(data.outputs)) {
    const group = output.contributions.find(row => row.key === 6);
    output.contributions[0].value += group.value;
    group.value = 0;
  }
  await page.route('**/model/assets/leader-day90-pair.json', route => route.fulfill({ json: data }));
  await page.goto('/demo/');
  const root = page.locator('#model-attribution');
  await expect(root.locator('.pair-groups-summary')).toContainText('5 непустых групп');
  await root.locator('.pair-method summary').click();
  await expect(root.locator('tbody tr')).toHaveCount(5);
  const row = root.getByRole('row', { name: /Входящий ICMP/ });
  await expect(row.locator('td').nth(0)).toHaveText('2');
  await expect(row.locator('td').nth(2)).toHaveText('0');
  await expect(row.locator('td').nth(3)).toHaveText('0');
  await expect(root.getByRole('row', { name: /Исходящий ICMP/ })).toHaveCount(0);
});
