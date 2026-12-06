const { createHash } = require('node:crypto');
const { readFile } = require('node:fs/promises');
const { expect, test } = require('@playwright/test');

const configuration = [
  'PT_TEST_DATABASE_URL',
  'PT_TEST_INFERENCE_URL',
  'PT_TEST_CANDIDATE_CSV',
  'PT_TEST_CANDIDATE_VERSION',
];

test('candidate model supports CSV import, clustering and workspace recovery', async ({ page }) => {
  test.skip(!configuration.slice(1).some(key => process.env[key]), 'requires an explicitly configured candidate');
  const missing = configuration.filter(key => !process.env[key]);
  expect(missing, 'Set all candidate test variables').toEqual([]);
  test.setTimeout(150_000);

  const csv = await readFile(process.env.PT_TEST_CANDIDATE_CSV);
  const digest = createHash('sha256').update(csv).digest('hex');
  const expectedVersion = process.env.PT_TEST_CANDIDATE_VERSION;
  const expectedManifest = process.env.PT_TEST_CANDIDATE_MANIFEST_SHA256;

  await page.goto('/lab/');
  await page.getByLabel('Имя пользователя').fill('browser-test');
  await page.getByLabel('Пароль').fill(process.env.PT_LAB_TEST_PASSWORD);
  await page.getByRole('button', { name: 'Войти', exact: true }).click();
  await expect(page.locator('body')).toHaveAttribute('data-ml-enabled', 'true');

  const prediction = page.waitForResponse(r => r.url().endsWith('/api/inference/embeddings'), {timeout: 75_000});
  await page.locator('#current-file').setInputFiles({name:'candidate.csv', mimeType:'text/csv', buffer:csv});
  const response = await prediction;
  expect(response.status(), 'The candidate rejected this CSV').toBe(200);
  const result = await response.json();
  expect(result.provenance.model_version).toBe(expectedVersion);
  expect(result.provenance.input_sha256).toBe(digest);
  if (expectedManifest) expect(result.provenance.artifact_manifest_sha256).toBe(expectedManifest);
  await expect(page.locator('#embedding-model')).toContainText(expectedVersion);

  await page.evaluate(() => { location.hash = 'groups'; });
  await expect(page.locator('#cluster-map circle')).toHaveCount(result.dataset.length);
  const groups = page.waitForEvent('download');
  await page.locator('#export-groups').click();
  const report = JSON.parse(await readFile(await (await groups).path(), 'utf8'));
  expect(report.model).toEqual(result.provenance);
  expect(report.groups.flatMap(group => group.members.map(host => host.id)).sort())
    .toEqual(result.dataset.map(host => host.id).sort());

  await page.getByText('Действия с набором', { exact: true }).click();
  const saving = page.waitForResponse(r => r.url().endsWith('/api/workspaces') && r.request().method() === 'POST');
  await page.locator('#save-workspace').click();
  const saved = await saving;
  expect(saved.status()).toBe(201);
  const { id } = await saved.json();
  await expect(page.locator('#save-state')).toHaveText('Сохранено на компьютере');

  const reopening = page.waitForResponse(r => r.url().endsWith('/api/workspaces/' + id));
  await page.reload();
  const restored = await (await reopening).json();
  expect(restored.inferenceId).toBe(result.jobId);
  expect(restored.inference.provenance).toEqual(result.provenance);
  expect(restored.inference.dataset).toEqual(result.dataset);
  await expect(page.locator('#group-source')).toContainText(expectedVersion);
});
