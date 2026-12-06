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
  const workspace = await (await page.request.get('/api/workspaces/' + id)).json();
  workspace.notes = {alpha: 'Keep this analyst note'};
  expect((await page.request.put('/api/workspaces/' + id, {
    data: workspace, headers: {Origin: new URL(page.url()).origin},
  })).status()).toBe(200);
  // Corrupt only this disposable PostgreSQL job, not the source workspace.
  require('node:child_process').execFileSync('python3', ['-c', `
import os, sys
from sqlalchemy import create_engine, text
engine = create_engine(os.environ['PT_TEST_DATABASE_URL'])
with engine.begin() as db:
    db.execute(text('UPDATE jobs SET result_sha256 = :bad WHERE id = :job'),
               {'bad': '0' * 64, 'job': sys.argv[1]})
engine.dispose()
`, prediction.jobId]);
  await page.reload();
  await expect(page.locator('#status')).toContainText('повреждены');
  await expect(page.locator('#embedding-model')).toBeHidden();
  await expect(page.locator('#operator-note')).toHaveValue('Keep this analyst note');
  await expect(page.locator('#network')).toContainText('beta');
  await page.getByText('Действия с набором', {exact: true}).click();
  const recalculate = page.getByRole('button', {name: 'Пересчитать эмбеддинги'});
  await page.route('**/api/inference/embeddings', route => route.fulfill({
    status: 503, contentType: 'application/json', body: JSON.stringify({error: 'Model unavailable'}),
  }));
  await recalculate.click();
  await expect(page.locator('#status')).toContainText('Не удалось пересчитать');
  await expect(page.locator('#operator-note')).toHaveValue('Keep this analyst note');
  await page.unroute('**/api/inference/embeddings');
  await page.getByText('Действия с набором', {exact: true}).click();
  const replaced = page.waitForResponse(r => r.url().endsWith('/api/workspaces/' + id) && r.request().method() === 'PUT');
  await recalculate.click();
  expect((await replaced).status()).toBe(200);
  await expect(page.locator('#status')).toContainText('в том же наборе');
  await page.reload();
  await expect(page.locator('#embedding-model')).toContainText('traffic-profile-v1');
  await expect(page.locator('#operator-note')).toHaveValue('Keep this analyst note');
  const restored = await (await page.request.get('/api/workspaces/' + id)).json();
  expect(restored.csv).toBe(csv);
  expect(restored.inferenceId).not.toBe(prediction.jobId);
  expect(restored.inference.dataset).toEqual(prediction.dataset);
  expect((await (await page.request.get('/api/workspaces')).json()).map(row => row.id)).toEqual([id]);

});
