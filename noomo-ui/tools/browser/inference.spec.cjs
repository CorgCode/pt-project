const { readFile } = require('node:fs/promises');
const { expect, test } = require('@playwright/test');

test('uploaded traffic is embedded, visualized and restored from PostgreSQL', async ({ page }) => {
  test.skip(!process.env.PT_TEST_DATABASE_URL, 'requires disposable PostgreSQL and the real inference service');
  await page.goto('/lab/');
  await page.getByLabel('Имя пользователя').fill('browser-test');
  await page.getByLabel('Пароль').fill(process.env.PT_LAB_TEST_PASSWORD);
  await page.getByRole('button', { name: 'Войти', exact: true }).click();
  await expect(page.locator('body')).toHaveAttribute('data-ml-enabled', 'true');
  const csv = 'src,dst,bytes,packets,proto,dst_port\nalpha,beta,800,10,tcp,443\nalpha,gamma,150,2,udp,53\nbeta,gamma,900,5,tcp,80\n';
  const result = page.waitForResponse(r => r.url().endsWith('/api/inference/embeddings'));
  await page.locator('#current-file').setInputFiles({
    name: 'observed.csv', mimeType: 'text/csv', buffer: Buffer.from(csv),
  });
  const response = await result;
  expect(response.status()).toBe(200);
  const prediction = await response.json();
  expect(prediction.schema).toBe('hostquery/1');
  expect(prediction.dataset.map(row => row.id)).toEqual(['alpha', 'beta', 'gamma']);
  expect(prediction.dataset[0].v.some(value => value > 0)).toBe(true);
  await expect(page.locator('#embedding-model')).toContainText('traffic-profile-v1');
  await expect(page.locator('#network')).toContainText('beta');
  await page.getByText('Действия с набором', { exact: true }).click();
  const saved = page.waitForResponse(r => r.url().endsWith('/api/workspaces') && r.request().method() === 'POST');
  await page.locator('#save-workspace').click();
  const saveResponse = await saved;
  expect(saveResponse.status()).toBe(201);
  const { id } = await saveResponse.json();
  const opened = page.waitForResponse(r => r.url().endsWith('/api/workspaces/' + id));
  await page.reload();
  const openResponse = await opened;
  expect((await openResponse.json()).inference.dataset).toEqual(prediction.dataset);
  await expect(page.locator('#embedding-model')).toContainText('traffic-profile-v1');
  await expect(page.locator('#network')).toContainText('beta');
  await page.evaluate(() => { location.hash = 'groups'; });
  await expect(page.locator('#group-source')).toContainText('traffic-profile-v1');
  await expect(page.locator('#cluster-map circle')).toHaveCount(3);

  await page.evaluate(() => { location.hash = 'changes'; });
  await page.locator('#baseline-file').setInputFiles({
    name: 'earlier.csv', mimeType: 'text/csv',
    buffer: Buffer.from('src,dst,bytes,packets,proto,dst_port\nalpha,beta,100,2,tcp,443\n'),
  });
  await expect(page.locator('#changes-source')).toContainText('из исходных CSV');
  await expect(page.locator('#change-detail')).toContainText('gamma');
  const changesExport = page.waitForEvent('download');
  await page.locator('#export-changes').click();
  const changesReport = await readFile(await (await changesExport).path(), 'utf8');
  expect(changesReport).toContain('признаки активности из исходных CSV');
  expect(changesReport).not.toContain('traffic-profile-v1');

  await page.locator('nav [data-view="case"]').click();
  await page.locator('#operator-note').fill('Сохранить после повторного расчёта');
  await page.locator('#host-label').fill('Обработанный узел');
  await page.locator('#compare-host').selectOption('gamma');
  await page.getByText('Действия с набором', { exact: true }).click();
  const refreshed = page.waitForResponse(r => r.url().endsWith('/api/inference/embeddings'));
  await page.locator('#refresh-embeddings').click();
  const refreshResponse = await refreshed;
  expect(refreshResponse.ok()).toBe(true);
  const next = await refreshResponse.json();
  expect(next.jobId).not.toBe(prediction.jobId);
  await expect(page.locator('#status')).toContainText('Эмбеддинги обновлены');
  await expect(page.locator('#view-case')).toBeVisible();
  await expect(page.locator('#operator-note')).toHaveValue('Сохранить после повторного расчёта');
  await expect(page.locator('#host-label')).toHaveValue('Обработанный узел');
  await expect(page.locator('#compare-host')).toHaveValue('gamma');
  const caseExport = page.waitForEvent('download');
  await page.locator('#export-case').click();
  const caseReport = JSON.parse(await readFile(await (await caseExport).path(), 'utf8'));
  expect(caseReport.model).toEqual(next.provenance);
  expect(caseReport.dimensions).toBe(next.stats.dimensions);
  expect(caseReport.observedTrafficComparison).toHaveLength(2);
  expect(caseReport.observedTrafficComparison[0]).toContain('950 / 0 байт');
  await expect(page.locator('#pair-traffic')).toContainText('950 / 0 байт');
  const htmlExport = page.waitForEvent('download');
  await page.locator('#export-readable').click();
  const htmlReport = await readFile(await (await htmlExport).path(), 'utf8');
  expect(htmlReport).toContain('traffic-profile-v1');
  expect(htmlReport).toContain('Группа устройства в текущем наборе');
  const beforeSave = await page.request.get('/api/workspaces/' + id);
  expect((await beforeSave.json()).inferenceId).toBe(prediction.jobId);

  await page.getByText('Действия с набором', { exact: true }).click();
  const updated = page.waitForResponse(r => r.url().endsWith('/api/workspaces/' + id) && r.request().method() === 'PUT');
  await page.locator('#save-workspace').click();
  expect((await updated).ok()).toBe(true);
  await expect(page.locator('#save-state')).toHaveText('Сохранено на компьютере');
  const reloaded = page.waitForResponse(r => r.url().endsWith('/api/workspaces/' + id));
  await page.reload();
  const persisted = await (await reloaded).json();
  expect(persisted.inferenceId).toBe(next.jobId);
  expect(persisted.baseline).toContain('alpha,beta');
  expect(persisted.notes.alpha).toBe('Сохранить после повторного расчёта');
  expect(persisted.annotations.alpha.label).toBe('Обработанный узел');

  require('node:child_process').execFileSync('python3', ['-c', `
import os, sys
from sqlalchemy import create_engine, text
engine = create_engine(os.environ['PT_TEST_DATABASE_URL'])
with engine.begin() as db:
    db.execute(text('UPDATE jobs SET result_sha256 = :bad WHERE id = :job'),
               {'bad': '0' * 64, 'job': sys.argv[1]})
engine.dispose()
`, next.jobId]);
  await page.reload();
  await expect(page.locator('#status')).toContainText('повреждены');
  await expect(page.locator('#embedding-model')).toContainText('Профили активности');
  await expect(page.locator('#operator-note')).toHaveValue('Сохранить после повторного расчёта');
  await page.getByText('Действия с набором', {exact: true}).click();
  const recalculate = page.getByRole('button', {name: 'Пересчитать эмбеддинги'});
  await page.route('**/api/inference/embeddings', route => route.fulfill({
    status: 503, contentType: 'application/json', body: JSON.stringify({error: 'Model unavailable'}),
  }));
  await recalculate.click();
  await expect(page.locator('#status')).toContainText('Не удалось обновить');
  await expect(page.locator('#operator-note')).toHaveValue('Сохранить после повторного расчёта');
  await page.unroute('**/api/inference/embeddings');
  await page.getByText('Действия с набором', {exact: true}).click();
  const replaced = page.waitForResponse(r => r.url().endsWith('/api/workspaces/' + id) && r.request().method() === 'PUT');
  await recalculate.click();
  expect((await replaced).status()).toBe(200);
  await expect(page.locator('#status')).toContainText('в том же наборе');
  await page.reload();
  await expect(page.locator('#embedding-model')).toContainText('traffic-profile-v1');
  await expect(page.locator('#operator-note')).toHaveValue('Сохранить после повторного расчёта');
  const restored = await (await page.request.get('/api/workspaces/' + id)).json();
  expect(restored.csv).toBe(csv);
  expect(restored.inferenceId).not.toBe(next.jobId);
  expect(restored.inference.dataset).toEqual(prediction.dataset);
  expect(restored.annotations.alpha.label).toBe('Обработанный узел');
  expect(restored.baseline).toBe(persisted.baseline);

});

test('CSV import uses local profiles during an outage and keeps edits made while waiting', async ({ page }) => {
  await page.goto('/lab/register/');
  await page.getByLabel('Имя пользователя').fill('outage-review');
  await page.getByLabel('Пароль').fill(process.env.PT_LAB_TEST_PASSWORD);
  await page.getByRole('button', { name: 'Зарегистрироваться' }).click();
  await expect(page).toHaveURL(/\/lab\/$/);
  await page.evaluate(() => { document.body.dataset.mlEnabled = 'true'; });

  let release;
  const waiting = new Promise(resolve => { release = resolve; });
  await page.route('/api/inference/embeddings', async route => {
    await waiting;
    await route.fulfill({ status: 503, json: { error: 'Модель временно недоступна.' } });
  });

  await page.locator('#current-file').setInputFiles({
    name: 'outage.csv', mimeType: 'text/csv',
    buffer: Buffer.from('src,dst,bytes,packets,proto,dst_port\nalpha,beta,800,10,TCP,443\nbeta,gamma,100,2,UDP,53\n'),
  });
  await expect(page.locator('#status')).toContainText('Вычисляем эмбеддинги');
  await page.locator('#to-case').click();
  await page.locator('#operator-note').fill('Отметка во время инференса');
  const previousSave = page.waitForResponse(r => r.url().endsWith('/api/workspaces') && r.request().method() === 'POST');
  release();
  const previous = await previousSave;
  expect(previous.ok()).toBe(true);
  expect(Object.values(previous.request().postDataJSON().notes)).toContain('Отметка во время инференса');

  await expect(page.locator('#workspace-name')).toHaveValue('outage');
  await expect(page.locator('#status')).toContainText('CSV загружен, используются локальные признаки');
  await page.evaluate(() => { location.hash = 'groups'; });
  await expect(page.locator('#group-source')).toHaveText('Профили активности из записей CSV');
  await expect(page.locator('#cluster-map circle')).toHaveCount(3);

  await page.getByText('Действия с набором', { exact: true }).click();
  const fallbackSave = page.waitForResponse(r => r.url().endsWith('/api/workspaces') && r.request().method() === 'POST');
  await page.locator('#save-workspace').click();
  const saved = await fallbackSave;
  expect(saved.ok()).toBe(true);
  expect(saved.request().postDataJSON()).not.toHaveProperty('inferenceId');
  await expect(page.locator('#save-state')).toHaveText('Сохранено на компьютере');

  await page.reload();
  await expect(page.locator('#workspace-name')).toHaveValue('outage');
  await expect(page.locator('#group-source')).toHaveText('Профили активности из записей CSV');
  await expect(page.locator('#cluster-map circle')).toHaveCount(3);

  await page.evaluate(() => { document.body.dataset.mlEnabled = 'true'; });
  // Reopen the data with model access enabled, as if inference were added to this deployment.
  await page.locator('#saved-workspaces button').filter({ hasText: 'outage' }).click();
  await page.getByText('Действия с набором', { exact: true }).click();
  await page.locator('#refresh-embeddings').click();
  await expect(page.locator('#status')).toContainText('Не удалось обновить эмбеддинги');
  await expect(page.locator('#group-source')).toHaveText('Профили активности из записей CSV');
  await expect(page.locator('#save-state')).toHaveText('Набор открыт');

  await page.unroute('/api/inference/embeddings');
  let finishRefresh;
  const delayed = new Promise(resolve => { finishRefresh = resolve; });
  await page.route('/api/inference/embeddings', async route => {
    await delayed;
    await route.fulfill({ json: { jobId: 'stale-result' } });
  });
  const pending = page.waitForRequest(r => r.url().endsWith('/api/inference/embeddings'));
  await page.getByText('Действия с набором', { exact: true }).click();
  await page.locator('#refresh-embeddings').click();
  await pending;
  await page.getByText('Действия с набором', { exact: true }).click();
  await page.locator('#sample-button').click();
  await expect(page.locator('#workspace-name')).toHaveValue('Знакомство с сетью');
  finishRefresh();
  await expect(page.locator('#refresh-embeddings')).toBeEnabled();
  await expect(page.locator('#refresh-embeddings')).toBeHidden();
  await expect(page.locator('#cluster-map circle')).toHaveCount(15);
  await expect(page.locator('#status')).toBeEmpty();
});
