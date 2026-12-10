// Non-destructive Playwright audit of the Hermes dashboard SPA.
// Policy: GET navigation only. Every non-GET request is aborted and
// recorded, except POST /api/auth/ws-ticket (single-use in-memory WS
// ticket mint required for the chat page socket). No button is ever
// clicked. Mutating-looking controls are inventoried from the DOM.
import { chromium } from 'playwright-core';
import { mkdirSync, writeFileSync } from 'node:fs';

const BASE = 'http://127.0.0.1:10002';
const EXEC = process.env.CHROME || '/home/michel/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome';
const CANDIDATES = ['/', '/chat', '/sessions', '/files', '/analytics', '/models', '/logs',
  '/cron', '/skills', '/plugins', '/mcp', '/channels', '/webhooks', '/pairing',
  '/profiles', '/config', '/env', '/system', '/docs'];
const MUTATING = /(create|add|delete|remove|save|update|edit|install|uninstall|restart|send|submit|upload|pair|revoke|enable|disable|start|stop|kill|clear|purge|reset|approve|reject|activate|deactivate|publish|run|execute|apply|import|export|sign out|log ?out|switch|toggle|new session|new chat|new profile|new job|new webhook|new channel)/i;
const ALLOW_POST = /\/api\/auth\/ws-ticket$/;

mkdirSync('/tmp/pw-audit/shots', { recursive: true });

const browser = await chromium.launch({ executablePath: EXEC, headless: true });
const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });

async function instrumentedPage(events) {
  const page = await context.newPage();
  page.on('console', (msg) => {
    const text = msg.text().slice(0, 300);
    if (msg.type() === 'error') events.consoleErrors.push(text);
    else if (msg.type() === 'warning') events.consoleWarnings.push(text);
  });
  page.on('pageerror', (err) => events.pageErrors.push(String(err).slice(0, 300)));
  page.on('requestfailed', (req) => {
    const u = new URL(req.url());
    events.failedRequests.push({ method: req.method(), path: u.pathname, error: req.failure()?.errorText ?? 'failed' });
  });
  page.on('response', (res) => {
    if (res.status() >= 400) {
      const u = new URL(res.url());
      events.badResponses.push({ status: res.status(), method: res.request().method(), path: u.pathname });
    }
  });
  await page.route('**/*', async (route) => {
    const req = route.request();
    const u = new URL(req.url());
    if (u.origin !== BASE) {
      events.blocked.push({ method: req.method(), path: u.pathname, reason: 'external-host' });
      return route.abort('blockedbyclient');
    }
    const m = req.method();
    if (!['GET', 'HEAD', 'OPTIONS'].includes(m) && !(m === 'POST' && ALLOW_POST.test(u.pathname))) {
      events.blocked.push({ method: m, path: u.pathname, reason: 'non-GET blocked (not run)' });
      return route.abort('blockedbyclient');
    }
    return route.continue();
  });
  return page;
}

function freshEvents() {
  return { consoleErrors: [], consoleWarnings: [], pageErrors: [], failedRequests: [], badResponses: [], blocked: [] };
}

async function settle(page) {
  await page.waitForTimeout(4000);
  try { await page.waitForLoadState('networkidle', { timeout: 6000 }); } catch { /* polling pages never idle */ }
}

// Phase A: discover routes from the live sidebar/nav on the root page.
const discEvents = freshEvents();
const discPage = await instrumentedPage(discEvents);
await discPage.goto(BASE + '/', { waitUntil: 'domcontentloaded', timeout: 30000 });
await settle(discPage);
const discovered = await discPage.evaluate(() => {
  const out = new Set();
  for (const a of document.querySelectorAll('a[href^="/"]')) {
    try { out.add(new URL(a.href).pathname); } catch { /* skip */ }
  }
  return [...out];
});
await discPage.close();
const routes = [...new Set([...discovered, ...CANDIDATES])].sort();
console.log('discovered:', discovered.join(', '));
console.log('auditing routes:', routes.join(', '));

// Phase B: visit every route one by one.
const results = [];
for (const route of routes) {
  const events = freshEvents();
  const page = await instrumentedPage(events);
  let navError = null;
  try {
    await page.goto(BASE + route, { waitUntil: 'domcontentloaded', timeout: 30000 });
    await settle(page);
  } catch (e) { navError = String(e).slice(0, 200); }
  const info = await page.evaluate(() => {
    const clean = (s) => (s || '').replace(/\s+/g, ' ').trim();
    const buttons = [];
    const seen = new Set();
    for (const b of document.querySelectorAll('button, [role="button"], a[role="button"]')) {
      const label = clean(b.getAttribute('aria-label') || b.innerText || b.title || '');
      if (label && !seen.has(label)) { seen.add(label); buttons.push(label.slice(0, 80)); }
    }
    const heading = clean(document.querySelector('h1, h2')?.textContent || '');
    const bodyStart = clean(document.body?.innerText || '').slice(0, 240);
    return { title: document.title, pathname: location.pathname, heading, bodyStart, buttons };
  }).catch((e) => ({ title: '', pathname: route, heading: '', bodyStart: '', buttons: [], evalError: String(e).slice(0, 200) }));
  const shot = '/tmp/pw-audit/shots/' + route.replace(/\//g, '_') + '.png';
  await page.screenshot({ path: shot }).catch(() => {});
  await page.close();
  const mutating = info.buttons.filter((b) => MUTATING.test(b));
  const row = {
    route,
    finalPath: info.pathname,
    title: info.title,
    heading: info.heading,
    navError,
    consoleErrors: events.consoleErrors,
    consoleWarnings: events.consoleWarnings,
    pageErrors: events.pageErrors,
    failedRequests: events.failedRequests,
    badResponses: events.badResponses,
    blocked: events.blocked,
    mutatingControlsNotClicked: mutating,
    buttonCount: info.buttons.length,
    bodyStart: info.bodyStart,
    screenshot: shot,
  };
  results.push(row);
  console.log(route, '->', info.pathname,
    '| consoleErr=' + events.consoleErrors.length,
    'pageErr=' + events.pageErrors.length,
    'failedReq=' + events.failedRequests.length,
    'http>=400=' + events.badResponses.length,
    'blocked=' + events.blocked.length,
    'mutatingControls=' + mutating.length);
}

writeFileSync('/tmp/pw-audit/report.json', JSON.stringify({ base: BASE, discovered, routes, results }, null, 2));
await browser.close();
console.log('report written: /tmp/pw-audit/report.json');
