// The work of kill_acceptance.py in one started session: first what is there after the kill, then new work until the next.
// kill_session.mjs <trial folder> <seed> <round> <focus: any|save|figure|export|checkpoint> [new]
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { createHash } from 'node:crypto';

const require = createRequire(path.join(path.resolve(import.meta.dirname, '../..'), 'V2.0/web/package.json'));
const { chromium, expect: plain } = require('@playwright/test');
const expect = plain.configure({ timeout: 60000 });
const [trial, seed, round, focus, fresh] = process.argv.slice(2);
const log = path.join(trial, 'steps.jsonl');
const note = (event, details = {}) => fs.appendFileSync(log, JSON.stringify({ event, at: Date.now(), round: Number(round), ...details }) + '\n');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
// mulberry32: the same seed and round give the same work again.
let state = createHash('sha256').update(`${seed}-${round}`).digest().readUInt32LE();
const random = () => { state = state + 0x6D2B79F5 | 0; let t = Math.imul(state ^ state >>> 15, 1 | state); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const pick = list => list[Math.floor(random() * list.length)];

const { debugPort } = JSON.parse(fs.readFileSync(path.join(trial, 'launcher.json')));
const { webUrl: origin } = JSON.parse(fs.readFileSync(path.join(trial, 'services.json')));
const browser = await chromium.connectOverCDP(`http://127.0.0.1:${debugPort}`);
const page = browser.contexts()[0].pages().find(item => item.url().startsWith(origin));
page.setDefaultTimeout(30000);
const get = async relative => { const answer = await page.request.get(origin + '/api/v1/' + relative, { timeout: 120000 }); if (!answer.ok()) throw new Error(`${answer.status()} ${relative}`); return answer; };

const charts = page.getByTestId('research-charts'), grid = page.getByTestId('research-table-grid'), board = page.getByTestId('figure-workspace');
const cell = (row, column) => grid.locator(`[data-id="${row}"] [data-field="c${column}"]`);
const tab = name => page.getByRole('tab', { name, exact: true }).click();
const all = charts.getByRole('button', { name: 'All settings', exact: true });
const TESTS = ['None', 'One-way ANOVA, Tukey-Kramer', 'Kruskal-Wallis test, Dunn'];
const figureTitle = board.getByRole('textbox', { name: 'Figure title', exact: true });
const chartTitle = charts.getByRole('textbox', { name: 'Chart title', exact: true });

/** What the screen shows of the draft: the values, the choices of the chart, and the title of the figure when asked. */
async function see(figure) {
  await expect(cell(8, 2)).toBeVisible();
  const cells = await page.evaluate(() => Array.from({ length: 9 }, (_, row) => Array.from({ length: 3 }, (_, column) =>
    document.querySelector(`[data-testid="research-table-grid"] [data-id="${row}"] [data-field="c${column}"]`)?.textContent.trim() ?? null)));
  if (await all.isVisible()) await all.click();
  const order = (await charts.getByRole('list', { name: 'Order of groups', exact: true }).getByRole('listitem').allInnerTexts()).map(text => text.replace(/\s*Control$/, '').trim());
  const test = await charts.getByTestId('chart-test').locator('input:checked').evaluate(input => input.closest('label')?.textContent.trim() ?? input.value);
  await charts.locator('[data-part="title"]').click();
  const title = await chartTitle.inputValue();
  await all.click();
  return { cells, order, test, title, figure };
}
/** Everything the project holds as saved, each file by its hash; a saved thing that cannot be read is a fault. */
async function saved(project) {
  const found = {}, base = `projects/${project}/research`;
  const file = async (name, address) => { found[name] = hash(await (await get(address)).body()); };
  for (const { id } of (await (await get(`${base}/charts`)).json()).charts) {
    for (const kind of ['json', 'png', 'svg', 'pdf']) await file(`chart ${id} ${kind}`, `${base}/charts/${id}/artifact/${kind}`);
  }
  for (const { id } of (await (await get(`${base}/figure-boards`)).json()).boards) {
    let view;
    // A figure that was being drawn at the kill is drawn after it.
    for (const end = Date.now() + 90000; ;) { view = await (await get(`${base}/figure-boards/${id}`)).json(); if (view.composed || view.artifactState === 'failed' || Date.now() > end) break; await new Promise(done => setTimeout(done, 300)); }
    if (!view.composed) throw new Error(`figure ${id} is ${view.artifactState}`);
    for (const kind of ['png', 'svg', 'pdf']) await file(`figure ${id} ${kind}`, `${base}/figure-boards/${id}/artifact/${kind}`);
  }
  const outputs = (await (await get(`${base}/outputs`)).json()).outputs;
  for (const { id } of outputs) await file(`output ${id}`, `${base}/outputs/${id}/download`);
  return found;
}

const before = fs.existsSync(log) ? fs.readFileSync(log, 'utf8').trim().split('\n').map(line => JSON.parse(line)) : [];
let project = before.findLast(item => item.event === 'project')?.project;
let now = null, step = before.findLast(item => item.event === 'step')?.step ?? 0;
try {
  // The program speaks the language of Windows at first; the words looked for here are English.
  if (!project && await page.locator('html').getAttribute('lang') !== 'en') { await page.request.post(origin + '/api/locale', { data: { locale: 'en' } }); await page.reload(); }
  if (project) {
    const started = Date.now();
    const known = [...new Set(before.filter(item => item.event === 'project').map(item => item.project))];
    const landed = new URL(page.url()).pathname;
    if (landed !== `/workspace/${project}`) await page.goto(`${origin}/workspace/${project}?workspace=research`);
    const research = page.getByTestId('research-workspace');
    await expect(research).toBeVisible();
    await expect(page.getByTestId('research-status')).not.toHaveText('Loading…');
    const warning = await page.getByTestId('desktop-recovery-warning').allInnerTexts();
    const opened = Date.now() - started;
    for (const button of await page.getByRole('button', { name: 'Use current saved state' }).all()) await button.click();
    // The figure is looked at first when the draft was left there; the table is where the values are.
    let figure = '';
    const drew = before.some(item => item.project === project && item.event === 'step' && item.figure);
    if (drew) { await tab('Figures'); await expect(board.getByRole('combobox', { name: 'Chart for panel A', exact: true })).toBeVisible(); await expect(board.getByTestId('figure-save-state')).not.toHaveText('Loading layout…'); figure = await figureTitle.inputValue(); await tab('Data and chart'); }
    await page.waitForTimeout(500);
    const later = await page.getByTestId('desktop-recovery-warning').allInnerTexts();
    now = await see(figure);
    const files = {};
    for (const item of known) Object.assign(files, await saved(item));
    note('found', { project, landed, opened, warning: [...warning, ...later], state: now, files });
  }
  if (fresh || !project) {
    await page.goto(origin + '/');
    await expect(page.getByTestId('home-dropzone')).toBeVisible();
    const rows = [['Vehicle', 'Drug 1', 'Drug 10'], ...Array.from({ length: 8 }, () => [800, 640, 330].map(mean => String(Math.round(mean + 120 * (random() - 0.5)))))];
    // An event of the page, so that the clipboard of this computer is left alone.
    await page.evaluate(text => {
      const clipboardData = new DataTransfer(); clipboardData.setData('text/plain', text);
      document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData, bubbles: true, cancelable: true }));
    }, rows.map(row => row.join('\t')).join('\n') + '\n');
    await page.waitForURL(/\/workspace\/[0-9a-f]{32}/, { waitUntil: 'commit' });
    project = new URL(page.url()).pathname.split('/').at(-1);
    await expect(charts.getByTestId('render-plan-chart').locator('canvas').first()).toBeVisible();
    note('project', { project });
    now = await see('');
    note('step', { project, step: ++step, kind: 'paste', state: now, done: true });
  }
  if (focus === 'none') process.exit(0);
  note('work');

  /** One edit: `want` is what the draft holds once it is made. */
  async function edit(kind, want, action) {
    step++;
    note('step', { project, step, kind, state: want, figure: kind.startsWith('figure'), done: false });
    await action();
    note('step', { project, step, kind, state: want, figure: kind.startsWith('figure'), done: true });
    if (want === null) { now = await see(now.figure); note('step', { project, step, kind, state: now, done: true }); }
    else now = want;
  }
  const steps = {
    async cell() {
      const row = 1 + Math.floor(random() * 8), column = Math.floor(random() * 3), value = String(200 + Math.floor(random() * 700));
      const cells = now.cells.map((line, at) => at === row ? line.map((old, place) => place === column ? value : old) : line);
      await edit('cell', { ...now, cells }, async () => {
        await cell(row, column).click(); await page.keyboard.type(value); await page.keyboard.press('Enter');
        await expect(cell(row, column)).toHaveText(value);
      });
    },
    async title() {
      const title = `Volume ${step}`;
      await charts.locator('[data-part="title"]').click();
      await edit('title', { ...now, title }, () => chartTitle.fill(title));
      await all.click();
    },
    async test() {
      const test = pick(TESTS.filter(name => name !== now.test));
      const radio = charts.getByTestId('chart-test').getByRole('radio', { name: test, exact: true });
      if (await radio.isEnabled()) await edit('test', { ...now, test }, () => radio.check());
    },
    async order() {
      const from = 1 + Math.floor(random() * 2), order = [...now.order];
      order.splice(from - 1, 0, ...order.splice(from, 1));
      await charts.getByRole('button', { name: `Move ${now.order[from]}`, exact: true }).focus();
      await edit('order', { ...now, order }, () => page.keyboard.press('ArrowUp'));
    },
    async undo() {
      const undo = page.getByRole('button', { name: /^Undo/ });
      if (await undo.isEnabled()) await edit('undo', null, () => undo.click());
    },
  };
  const wait = action => new Promise(done => setTimeout(done, action));
  async function saveChart() {
    await steps.title();
    const save = page.getByRole('button', { name: 'Save chart', exact: true });
    await expect(save).toBeEnabled();
    note('begin', { kind: 'save' });
    await save.click();
    await expect(page.getByTestId('chart-state')).toHaveText('Saved');
    note('saved', { kind: 'save', files: await saved(project) });
  }
  async function figures(action) {
    await tab('Figures');
    const first = board.getByRole('combobox', { name: 'Chart for panel A', exact: true });
    await expect(first).toBeVisible();
    if (/^\W*$|No chart|Empty|Choose/i.test(await first.innerText())) { await first.click(); await page.getByRole('option', { name: /Volume/ }).first().click(); }
    const title = `Figure ${step}`;
    await edit('figure title', { ...now, figure: title }, () => figureTitle.fill(title));
    if (action) await action();
    await tab('Data and chart');
  }
  async function saveFigure() {
    note('begin', { kind: 'figure' });
    await page.getByRole('button', { name: 'Save new layout revision', exact: true }).click();
    await expect(board.getByTestId('figure-save-state')).toHaveText('Saved locally');
    note('saved', { kind: 'figure', files: await saved(project) });
  }
  async function freeze() {
    await tab('Outputs');
    const reuse = page.getByTestId('reuse-workspace');
    await reuse.getByRole('combobox', { name: 'Saved figure for template / output', exact: true }).click();
    await page.getByRole('option', { name: /Figure/ }).first().click();
    await reuse.getByRole('button', { name: 'Preview included output files', exact: true }).click();
    await reuse.getByRole('checkbox', { name: 'I reviewed the included data, identifiers and notes' }).check();
    note('begin', { kind: 'export' });
    await reuse.getByRole('button', { name: 'Save frozen output', exact: true }).click();
    await expect(reuse.getByRole('link', { name: /Download research ZIP/ })).toBeVisible();
    note('saved', { kind: 'export', files: await saved(project) });
    await tab('Data and chart');
  }
  const some = async count => { for (let left = count; left > 0; left--) { await steps[pick(['cell', 'cell', 'cell', 'title', 'test', 'order', 'undo'])](); await wait(random() * 400); } };
  const have = async () => Object.keys(await saved(project));
  for (let turn = 0; ; turn++) {
    await some(2 + Math.floor(random() * 4));
    if (focus === 'save' || (focus === 'any' && turn === 0)) await saveChart();
    else if (focus === 'figure' || focus === 'export' || (focus === 'any' && turn === 1)) {
      if (!(await have()).some(name => name.startsWith('chart'))) await saveChart();
      await figures(focus === 'any' || (focus === 'export' && (await have()).some(name => name.startsWith('figure'))) ? undefined : saveFigure);
      if (focus === 'export') await freeze();
    }
    if (focus === 'checkpoint') note('begin', { kind: 'checkpoint' });
  }
} catch (error) {
  // After the kill nothing answers any more: only what goes wrong before it is a fault.
  note('ended', { message: String(error.stack ?? error).slice(0, 1500) });
  try { await page.screenshot({ path: path.join(trial, `ended-${round}.png`) }); } catch { /* the page is gone */ }
  process.exit(1);
}
