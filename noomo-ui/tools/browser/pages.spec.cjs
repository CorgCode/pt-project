const { expect, test } = require('@playwright/test');
test.use({ launchOptions: { args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] } });

function watchErrors(page) {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', response => {
    if (response.status() >= 400) errors.push(`${response.status()} ${response.url()}`);
  });
  return errors;
}

for (const width of [320, 1440]) {
  test(`model and workspace work at ${width}px`, async ({ page }, testInfo) => {
    const errors = watchErrors(page);
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto('/model/');
    const contents = page.getByRole('navigation', { name: 'На этой странице' });
    await expect(contents.getByRole('link')).toHaveCount(11);
    await contents.getByRole('link', { name: 'Результаты на LANL' }).click();
    await expect(page).toHaveURL(/#results$/);
    await expect(page.locator('#results h2')).toBeInViewport();
    await page.screenshot({ path: testInfo.outputPath('model-results.png') });
    for (const image of await page.locator('.model-figure img, .source-figure img').all()) {
      await image.evaluate(node => node.loading = 'eager');
      await expect.poll(() => image.evaluate(node => node.naturalWidth)).toBeGreaterThan(0);
    }
    await page.locator('header a[href="/lab/"]').click();
    await page.getByLabel('Имя пользователя').fill('browser-test');
    await page.getByLabel('Пароль').fill(process.env.PT_LAB_TEST_PASSWORD);
    await page.getByRole('button', { name: 'Войти', exact: true }).click();
    await expect(page).toHaveURL(/\/lab\/$/);
    await expect(page.locator('#directory-count')).toHaveText('15');
    await page.locator('nav').getByText('Ещё разделы').click();
    await page.locator('nav [data-view="contacts"]').click();
    await expect(page.locator('#contacts-title')).toBeVisible();
    await page.locator('nav [data-view="changes"]').click();
    await page.locator('#change-scenario').click();
    await expect(page.locator('#change-detail')).toContainText('service-4');
    const viewportWidth = await page.evaluate(() => document.documentElement.scrollWidth);
    expect(viewportWidth).toBeLessThanOrEqual(width);
    expect(errors).toEqual([]);
  });
}

test('the model page keeps its reading position while diagrams load', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.addInitScript(() => {
    window.scrollResets = 0;
    const scrollTo = window.scrollTo.bind(window);
    window.scrollTo = (...args) => {
      const top = typeof args[0] === 'object' ? args[0]?.top : args[1];
      if (top === 0 && window.scrollY > 100) window.scrollResets++;
      return scrollTo(...args);
    };
  });
  await page.goto('/model/');
  const diagram = page.locator('.model-figure img[loading="lazy"]').last();
  await page.mouse.wheel(0, 2200);
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(1800);
  const readingPosition = await page.evaluate(() => window.scrollY);
  await diagram.evaluate(async (image) => {
    image.loading = 'eager';
    await image.decode();
    // Let any layout work triggered by the image finish.
    await new Promise(resolve => setTimeout(resolve, 250));
  });
  expect(await page.evaluate(() => window.scrollResets)).toBe(0);
  expect(await page.evaluate(() => window.scrollY)).toBeGreaterThanOrEqual(readingPosition);
  const contents = page.getByRole('navigation', { name: 'На этой странице' });
  await contents.getByRole('link', { name: 'Результаты на LANL' }).click();
  await expect(page).toHaveURL(/#results$/);
  await expect(page.locator('#results h2')).toBeInViewport();
});

test('legacy routes point to the current content and preserve useful deep links', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  for (const [old, next] of [
    ['/work/', /\/lab\/login\/$/],
    ['/contact/', /\/model\/$/],
    ['/product/', url => url.pathname === '/' && !url.hash],
    ['/product/#results', /\/model\/#results$/],
  ]) {
    await page.goto(old);
    await expect(page).toHaveURL(next);
  }
  await expect(page.locator('#results h2')).toBeInViewport();
});

test('mobile chart labels fit inside their SVG view boxes', async ({ page }) => {
  for (const name of ['score-comparison-mobile.svg', 'recency-mobile.svg']) {
    await page.goto(`/model/assets/${name}`);
    const clipped = await page.evaluate(() => {
      const svg = document.documentElement;
      const view = svg.viewBox.baseVal;
      const inverse = svg.getCTM().inverse();
      return [...svg.querySelectorAll('g[id^="text_"]')].filter(group => {
        const { x, y, width, height } = group.getBBox();
        const matrix = inverse.multiply(group.getCTM());
        return [new DOMPoint(x, y), new DOMPoint(x + width, y), new DOMPoint(x, y + height), new DOMPoint(x + width, y + height)]
          .map(point => point.matrixTransform(matrix))
          .some(point => point.x < view.x - 0.6 || point.x > view.x + view.width + 0.6 ||
            point.y < view.y - 0.6 || point.y > view.y + view.height + 0.6);
      }).map(group => group.id);
    });
    expect(clipped, name).toEqual([]);
  }
});

test.describe('native WebGL scene', () => {
  for (const [width, height] of [[320, 568], [1440, 900], [3440, 1440]]) {
    test(`scene captions and footer links work at ${width}px`, async ({ page }, testInfo) => {
      test.setTimeout(90_000);
      const errors = watchErrors(page);
      await page.setViewportSize({ width, height });
      await page.goto('/');
      const start = page.getByRole('button', { name: 'Начать исследование сети' });
      await expect(start).toBeVisible({ timeout: 45_000 });
      await expect(page.getByRole('link', { name: 'Без 3D' })).toHaveCount(0);
      await start.click();
      const enter = page.getByRole('button', { name: 'К сценам' });
      await expect(enter).toBeVisible({ timeout: 20_000 });
      await enter.click();
      await expect(enter).toHaveCount(0);
      const active = page.locator('.pt-product-copy:not([hidden])');
      const chapters = [
        [0, 'Понять, что происходит в сети'],
        [1, 'Поведение видно по связям'],
        [2, 'От одного устройства — к похожим'],
        [3, 'Контекст для оператора SOC'],
        [4, 'Попробуйте на своих данных'],
      ];
      for (const [index, title] of chapters) {
        const y = (2 + (index + .4) * 4) / 25 * (10500 - height);
        // A scene transition briefly locks scroll. Retry until its scroll controller releases the page.
        await expect(async () => {
          await page.evaluate(y => window.scrollTo(0, y), y);
          await expect(active).toContainText(title, { timeout: 2500 });
        }).toPass({ timeout: 12_000 });
        await expect(active).toHaveCount(1);
        const bounds = await active.boundingBox();
        expect(bounds.y).toBeGreaterThanOrEqual(60);
        expect(bounds.y + bounds.height).toBeLessThanOrEqual(height);
        expect(await active.locator('p').evaluate(node => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(1);
      }
      await page.evaluate(() => window.scrollTo(0, 11650));
      await expect(active).toHaveCount(0);
      await page.evaluate(() => window.__ptGoChapter('demo'));
      await expect(page.locator('body')).toHaveClass(/pt-footer-visible/);
      await expect(page.locator('.pt-home-lab')).toBeHidden();
      const footer = page.locator('.pt-landing-footer');
      const lab = footer.getByRole('link', { name: 'Начать', exact: true });
      await expect(lab).toBeInViewport();
      await expect(footer.getByRole('link', { name: 'Как это работает?' })).toHaveAttribute('href', '/model/');
      await expect(footer.getByRole('heading')).toHaveText('Откройте рабочее пространство');
      expect(await footer.evaluate(node => getComputedStyle(node).position)).toBe('relative');
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      expect(await footer.locator('h2').evaluate(node => getComputedStyle(node).fontFamily)).toContain('PTSceneDisplay');
      await lab.focus();
      await expect(lab).toBeFocused();
      await page.screenshot({ path: testInfo.outputPath('scene-final.png') });
      await expect(async () => {
        await page.evaluate(() => window.scrollTo(0, 3.6 / 25 * (10500 - innerHeight)));
        await expect(active).toContainText(chapters[0][1], { timeout: 2500 });
      }).toPass({ timeout: 12_000 });
      await expect(lab).not.toBeInViewport();
      await expect(page.locator('body')).not.toHaveClass(/pt-footer-visible/);
      await page.evaluate(() => window.__ptGoChapter('demo'));
      await lab.click();
      await expect(page).toHaveURL(/\/lab\/login\/$/);
      expect(errors).toEqual([]);
    });
  }
  test('the start button responds to a touch tap', async ({ browser, baseURL }) => {
    test.setTimeout(70_000);
    const page = await browser.newPage({
      baseURL, viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true,
      reducedMotion: 'reduce',
    });
    try {
      await page.goto('/');
      const start = page.getByRole('button', { name: 'Начать исследование сети' });
      await expect(start).toBeVisible({ timeout: 45_000 });
      await start.tap();
      await expect(page.getByRole('button', { name: 'К сценам' })).toBeVisible({ timeout: 20_000 });
    } finally {
      await page.close();
    }
  });
});

test('home links remain usable when WebGL context creation fails', async ({ page }) => {
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function(type, ...args) {
      return /webgl/.test(type) ? null : original.call(this, type, ...args);
    };
  });
  const errors = watchErrors(page);
  await page.setViewportSize({ width: 320, height: 800 });
  await page.goto('/');
  const fallback = page.locator('main.pt-scene-error');
  await expect(fallback.getByRole('status')).toContainText('WebGL недоступен');
  await expect(fallback.getByRole('link', { name: 'Посмотреть модель' })).toBeVisible();
  await fallback.getByRole('link', { name: 'Открыть демо' }).click();
  await expect(page).toHaveURL(/\/demo\/$/);
  await expect(page.locator('#neighbor-network .clear-node').first()).toBeVisible();
  expect(errors).toEqual([]);
});

test('home links to the model with JavaScript disabled', async ({ browser, baseURL }) => {
  const page = await browser.newPage({ baseURL, javaScriptEnabled: false });
  try {
    await page.goto('/');
    const link = page.getByRole('link', { name: 'Посмотреть модель' });
    await expect(link).toBeVisible();
    await link.click();
    await expect(page).toHaveURL(/\/model\/$/);
    await expect(page.locator('#results h2')).toBeVisible();
  } finally {
    await page.close();
  }
});
