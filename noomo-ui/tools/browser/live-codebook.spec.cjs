const {test, expect} = require('@playwright/test');
const {randomBytes} = require('node:crypto');
const fs = require('node:fs');

test('container stack: sign in, upload original NetFlow and calculate both SHAP schemes', async ({page}, testInfo) => {
  test.skip(!process.env.PT_LIVE_CODEBOOK_URL || !process.env.PT_LIVE_CODEBOOK_CSV, 'Requires real Codebook, PostgreSQL and original NetFlow');
  test.setTimeout(1_200_000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto('/lab/register/?next=/demo/');
  await page.locator('[name=name]').fill('live-' + randomBytes(6).toString('hex'));
  await page.locator('[name=password]').fill(randomBytes(24).toString('hex'));
  await page.getByRole('button', {name:'Зарегистрироваться',exact:true}).click();
  await expect(page).toHaveURL(/\/demo\/$/);
  const root=page.locator('#model-attribution');
  await expect(root.locator('.pair-result')).toBeVisible();
  await expect(page.locator('#model-sign-in')).toBeHidden();
  await page.locator('#csv-file').setInputFiles(process.env.PT_LIVE_CODEBOOK_CSV);
  await page.locator('#encode-model-pair').click();
  await expect(root.locator('.pair-status')).toContainText('Соседи найдены по эмбеддингам модели', {timeout:90_000});
  const evidence=[];
  for (const grouping of ['service','protocol']) {
    await root.getByLabel('Сгруппировать',{exact:true}).selectOption(grouping);
    await page.locator('#calculate-model-pair').click();
    await page.waitForFunction(() => {
      const root=document.querySelector('#model-attribution');
      return !root.querySelector('.pair-result').hidden || root.querySelector('.pair-status').dataset.error==='true';
    }, null, {timeout:900_000});
    await expect(root.locator('.pair-result')).toBeVisible();
    await expect(root.locator('.pair-status')).not.toHaveAttribute('data-error','true');
    await expect(root.locator('.pair-protocols h3')).toHaveText(grouping==='service'?'Исходящий трафик по сервисам':'Исходящий трафик по протоколам');
    const download=page.waitForEvent('download');
    await root.locator('.pair-save').click();
    const file=await download;
    const result=JSON.parse(fs.readFileSync(await file.path(),'utf8'));
    expect(result.grouping).toBe(grouping);
    expect(result.rank).toBe(1);
    expect(result.model.checkpoint_sha256).toBe('a1c4bfa15ed0c227aefd981f59b87769aece146efb232da90617e4f561b10211');
    expect(result.model_calls).toBeGreaterThan(1);
    for (const output of Object.values(result.outputs))
      expect(Math.abs(output.base_value+output.contributions.reduce((sum,row)=>sum+row.value,0)-output.value)).toBeLessThan(1e-8);
    evidence.push({grouping,model_calls:result.model_calls,a:result.a,b:result.b,rank:result.rank,sha256:result.sha256});
    await root.screenshot({path:testInfo.outputPath(grouping+'.png')});
  }
  fs.writeFileSync(testInfo.outputPath('real-model-evidence.json'),JSON.stringify(evidence,null,2));
  expect(errors).toEqual([]);
});
