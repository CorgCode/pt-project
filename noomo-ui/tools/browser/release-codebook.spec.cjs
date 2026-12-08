const {test, expect} = require('@playwright/test');
const fs = require('node:fs');
const crypto = require('node:crypto');

test('fresh release: sign in, upload full real NetFlow, predict during SHAP and finish both schemes', async ({page, baseURL}, testInfo) => {
  test.skip(!process.env.PT_RELEASE_PASSWORD_FILE || !process.env.PT_LIVE_CODEBOOK_CSV, 'Requires the separately provisioned full Codebook release');
  test.setTimeout(720000);
  const csv = fs.readFileSync(process.env.PT_LIVE_CODEBOOK_CSV, 'utf8');
  expect(csv.trim().split(/\r?\n/)).toHaveLength(10001);
  const digest = crypto.createHash('sha256').update(csv).digest('hex');
  expect(digest).toBe('f2c12bf12d71c1898ada6591ef85c29c60a7ec10492020e98ddf6424ea9076b0');
  const errors = []; page.on('pageerror', error=>errors.push(error.message));
  await page.goto('/lab/login/?next=/demo/');
  await page.getByLabel('Имя пользователя').fill(process.env.PT_RELEASE_USER || 'analyst');
  await page.getByLabel('Пароль').fill(fs.readFileSync(process.env.PT_RELEASE_PASSWORD_FILE, 'utf8').trim());
  await page.getByRole('button', {name:'Войти', exact:true}).click();
  await expect(page).toHaveURL(/\/demo\/$/);
  const root = page.locator('#model-attribution');
  await expect(root.locator('.pair-result')).toBeVisible();
  await page.locator('#csv-file').setInputFiles(process.env.PT_LIVE_CODEBOOK_CSV);
  const prediction = page.waitForResponse(response=>response.url().endsWith('/api/inference/embeddings'));
  await page.locator('#encode-model-pair').click();
  const response = await prediction;
  expect(response.ok()).toBe(true);
  const initial = await response.json();
  expect(initial.dataset).toHaveLength(118);
  expect(initial.provenance.checkpoint_sha256).toBe('a1c4bfa15ed0c227aefd981f59b87769aece146efb232da90617e4f561b10211');
  await expect(root.locator('.pair-status')).toContainText('Соседи найдены');
  await page.locator('#lab-host').selectOption('VPN');
  await expect(page.locator('#compare-host')).toHaveValue('Comp915658');
  const evidence = [];
  for(const scheme of ['protocol', 'service']) {
    await root.getByLabel('Группировка для SHAP', {exact:true}).selectOption(scheme);
    const running = page.waitForResponse(async reply=> {
      if(!reply.url().includes('/api/explanations/') || !reply.ok())return false;
      const body=await reply.json(); return body.status==='running' && body.completed>0;
    }, {timeout:120000});
    await page.locator('#calculate-model-pair').click();
    await running;
    const during = await page.request.post(baseURL+'/api/inference/embeddings', {
      headers:{Origin:new URL(baseURL).origin}, data:{csv}, timeout:120000});
    expect(during.ok()).toBe(true);
    expect((await during.json()).dataset).toEqual(initial.dataset);
    await page.waitForFunction(()=> {
      const root=document.querySelector('#model-attribution');
      return !root.querySelector('.pair-result').hidden || root.querySelector('.pair-status').dataset.error==='true';
    }, null, {timeout:600000});
    await expect(root.locator('.pair-result')).toBeVisible();
    await expect(root.locator('.pair-status')).not.toHaveAttribute('data-error','true');
    const download = page.waitForEvent('download');
    await root.locator('.pair-save').click();
    const result=JSON.parse(fs.readFileSync(await (await download).path(), 'utf8'));
    expect(result.grouping).toBe(scheme);
    expect(result.input_sha256).toBe(digest);
    expect(result.background_size).toBe(5);
    expect(result.calculation.status).toBe('REAL');
    expect(result.calculation.input_records).toBe(10000);
    expect(result.embeddings).toEqual(initial.dataset);
    expect(result.calculation.runtime.device).toEqual(['cpu']);
    for(const output of Object.values(result.outputs))
      expect(Math.abs(output.base_value+output.contributions.reduce((s,x)=>s+x.value,0)-output.value)).toBeLessThan(1e-8);
    evidence.push({scheme, calls:result.model_calls, seconds:result.calculation.seconds, sha256:result.sha256,
      runtime:result.calculation.runtime, input_sha256:result.input_sha256});
    fs.writeFileSync(testInfo.outputPath(scheme+'.json'), JSON.stringify(result));
  }
  fs.writeFileSync(testInfo.outputPath('real-release-evidence.json'), JSON.stringify(evidence,null,2));
  expect(errors).toEqual([]);
});
