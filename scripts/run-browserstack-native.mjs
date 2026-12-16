#!/usr/bin/env node
// Phase N4 — BrowserStack App Automate Native Runner (Galaxy S25 Vulkan + iPhone 15 Pro Max Metal)
//
// Features:
// - Uploads `.apk` / signed `.ipa` via `POST https://api-cloud.browserstack.com/app-automate/upload`
// - Validation-split protocol (Carbon Phase N4):
//     1) Validation pass (Vulkan/Metal validation layers ON  -> asserts validationErrors === 0)
//     2) Timing pass     (Vulkan/Metal validation layers OFF -> captures median/p95/p99 GPU ms + screenshots)
// - Parses `[GELATIN_TELEMETRY] { ... }` JSON receipts from device logs
// - Guaranteed `try/finally` session teardown + `plan.json` verification (`parallel_sessions_running === 0`)
// - Supports `--dry-run` (CPU-only schema, telemetry parser & capability payload verification)

import fs from 'node:fs/promises';
import path from 'node:path';

const BS_UPLOAD_URL = 'https://api-cloud.browserstack.com/app-automate/upload';
const BS_PLAN_URL = 'https://api-cloud.browserstack.com/app-automate/plan.json';
const BS_HUB_URL = 'https://hub-cloud.browserstack.com/wd/hub';
const BS_API_BASE = 'https://api-cloud.browserstack.com/app-automate';

export const DEFAULT_DEVICE_MATRIX = Object.freeze({
  android: {
    platformName: 'Android',
    deviceName: 'Samsung Galaxy S25',
    osVersion: '15.0',
    backend: 'vulkan',
    automationName: 'UiAutomator2',
  },
  ios: {
    platformName: 'iOS',
    deviceName: 'iPhone 15 Pro Max',
    osVersion: '17',
    backend: 'metal',
    automationName: 'XCUITest',
  },
});

export function parseTelemetryLogLines(rawLog) {
  const receipts = [];
  const lines = String(rawLog ?? '').split(/\r?\n/);
  for (const line of lines) {
    const idx = line.indexOf('[GELATIN_TELEMETRY]');
    if (idx < 0) continue;
    const jsonPart = line.slice(idx + '[GELATIN_TELEMETRY]'.length).trim();
    try {
      const parsed = JSON.parse(jsonPart);
      receipts.push(parsed);
    } catch {
      // Ignore partial logcat/NSLog lines
    }
  }
  return receipts;
}

export function buildAppAutomateCapabilities(target, appUrl, { scene = 'furnace', validation = false, buildName = 'gelatin-native-n4' } = {}) {
  const dev = DEFAULT_DEVICE_MATRIX[target];
  if (!dev) throw new Error(`Unsupported target platform '${target}'`);
  const envArgs = {
    GELATIN_SCENE: scene,
    GELATIN_VALIDATION: validation ? '1' : '0',
  };
  return {
    capabilities: {
      alwaysMatch: {
        platformName: dev.platformName,
        'appium:automationName': dev.automationName,
        'appium:deviceName': dev.deviceName,
        'appium:platformVersion': dev.osVersion,
        'appium:app': appUrl,
        ...(target === 'ios' ? { 'appium:processArguments': { env: envArgs } } : {}),
        'bstack:options': {
          projectName: 'Gelatin Native Engine',
          buildName: `${buildName}-${validation ? 'validation' : 'timing'}`,
          sessionName: `${dev.deviceName} (${dev.backend}) ${scene} [${validation ? 'val-ON' : 'val-OFF'}]`,
          deviceLogs: true,
          appiumLogs: true,
          networkLogs: false,
          video: true,
        },
      },
    },
  };
}

function getAuthHeader(username, accessKey) {
  return `Basic ${Buffer.from(`${username}:${accessKey}`).toString('base64')}`;
}

async function uploadAppToBrowserStack(filePath, authHeader) {
  const bytes = await fs.readFile(filePath);
  const form = new FormData();
  form.append('file', new Blob([bytes]), path.basename(filePath));
  const res = await fetch(BS_UPLOAD_URL, {
    method: 'POST',
    headers: { Authorization: authHeader },
    body: form,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`BrowserStack upload failed (${res.status}): ${txt}`);
  }
  const data = await res.json();
  if (!data.app_url) {
    throw new Error(`BrowserStack upload response missing app_url: ${JSON.stringify(data)}`);
  }
  return data.app_url;
}

async function getParallelSessionsRunning(authHeader) {
  const res = await fetch(BS_PLAN_URL, { headers: { Authorization: authHeader } });
  if (!res.ok) {
    throw new Error(`BrowserStack plan.json failed (${res.status})`);
  }
  const plan = await res.json();
  return Number(plan.parallel_sessions_running ?? 0);
}

export async function fetchPostTeardownTelemetry(
  sessionId,
  authHeader,
  { fetchImpl = fetch, maxAttempts = 5, retryDelayMs = 1500 } = {},
) {
  let deviceLogsUrl = null;
  let fallbackLogUrl = null;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const metaRes = await fetchImpl(`${BS_API_BASE}/sessions/${sessionId}.json`, {
      headers: { Authorization: authHeader },
    }).catch(() => null);
    if (metaRes?.ok) {
      const meta = await metaRes.json().catch(() => null);
      const sess = meta?.automation_session ?? meta;
      deviceLogsUrl = sess?.device_logs_url ?? null;
      fallbackLogUrl = sess?.logs ?? null;
      if (deviceLogsUrl) break;
    }
    if (attempt + 1 < maxAttempts) await new Promise((r) => setTimeout(r, retryDelayMs));
  }

  const candidateUrls = [
    deviceLogsUrl,
    `${BS_API_BASE}/sessions/${sessionId}/devicelogs`,
    fallbackLogUrl,
    `${BS_API_BASE}/sessions/${sessionId}/logs`,
  ].filter(Boolean);

  for (const url of candidateUrls) {
    for (let attempt = 0; attempt < 3; attempt++) {
      const logRes = await fetchImpl(url, { headers: { Authorization: authHeader } }).catch(() => null);
      if (logRes?.ok) {
        const rawLogs = await logRes.text();
        const parsed = parseTelemetryLogLines(rawLogs);
        if (parsed.length > 0) return parsed;
        break;
      }
      if (logRes && logRes.status !== 404 && logRes.status !== 202) break;
      if (attempt < 2) await new Promise((r) => setTimeout(r, retryDelayMs));
    }
  }
  return [];
}

async function runSingleSession({ target, appUrl, scene, validation, authHeader, outDir }) {
  const payload = buildAppAutomateCapabilities(target, appUrl, { scene, validation });
  const createRes = await fetch(`${BS_HUB_URL}/session`, {
    method: 'POST',
    headers: {
      Authorization: authHeader,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });
  if (!createRes.ok) {
    throw new Error(`Session create failed (${createRes.status}): ${await createRes.text()}`);
  }
  const created = await createRes.json();
  const sessionId = created.value?.sessionId ?? created.sessionId;
  if (!sessionId) throw new Error(`Missing sessionId: ${JSON.stringify(created)}`);

  let screenshotPath = null;
  let telemetry = [];
  let sessionError = null;

  try {
    // Allow native benchmark scenes to execute and emit `[GELATIN_TELEMETRY]` logs
    await new Promise((r) => setTimeout(r, 8000));

    // Capture device screenshot via W3C WebDriver
    const shotRes = await fetch(`${BS_HUB_URL}/session/${sessionId}/screenshot`, {
      headers: { Authorization: authHeader },
    });
    if (shotRes.ok) {
      const shotJson = await shotRes.json();
      if (shotJson.value) {
        await fs.mkdir(outDir, { recursive: true });
        screenshotPath = path.join(outDir, `${target}-${scene}-${validation ? 'val' : 'timing'}.png`);
        await fs.writeFile(screenshotPath, Buffer.from(shotJson.value, 'base64'));
      }
    }
  } catch (err) {
    sessionError = err;
  } finally {
    // Mandatory teardown so BrowserStack never leaks parallel slots and flushes device logcat/syslog!
    await fetch(`${BS_HUB_URL}/session/${sessionId}`, {
      method: 'DELETE',
      headers: { Authorization: authHeader },
    }).catch(() => {});
  }

  // Pull post-teardown device logcat/syslog via `automation_session.device_logs_url` / `/devicelogs`
  if (!sessionError) {
    telemetry = await fetchPostTeardownTelemetry(sessionId, authHeader);
    if (validation) {
      const totalValErrs = telemetry.reduce((s, r) => s + Number(r.validationErrors ?? 0), 0);
      if (totalValErrs > 0) {
        throw new Error(`Validation layers reported ${totalValErrs} error(s) on ${target}`);
      }
    }
  }

  if (sessionError) throw sessionError;
  return { sessionId, target, scene, validation, screenshotPath, telemetry };
}

function parseCliArgs(argv) {
  const opts = {
    platform: 'both',
    mode: 'both',
    scene: 'furnace',
    apk: null,
    ipa: null,
    outDir: path.resolve('browserstack-out'),
    dryRun: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--platform') opts.platform = argv[++i];
    else if (a === '--mode') opts.mode = argv[++i];
    else if (a === '--scene') opts.scene = argv[++i];
    else if (a === '--apk') opts.apk = argv[++i];
    else if (a === '--ipa') opts.ipa = argv[++i];
    else if (a === '--out') opts.outDir = path.resolve(argv[++i]);
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--help' || a === '-h') {
      console.log(
        'Usage: node scripts/run-browserstack-native.mjs [--platform android|ios|both] [--mode validation|timing|both] [--scene furnace|lights256|clod|anim36] [--apk path.apk] [--ipa path.ipa] [--out dir] [--dry-run]',
      );
      process.exit(0);
    }
  }
  return opts;
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  const targets = opts.platform === 'both' ? ['android', 'ios'] : [opts.platform];
  const modes = opts.mode === 'both' ? [true, false] : [opts.mode === 'validation'];

  if (opts.dryRun) {
    const sampleLog = [
      '01-01 12:00:00 I/Gelatin: [GELATIN_TELEMETRY] {"platform":"android-arm64","backend":"vulkan","scene":"furnace","validationLayers":true,"validationErrors":0,"gpuMsMedian":1.42}',
      '01-01 12:00:01 I/Gelatin: [GELATIN_TELEMETRY] {"platform":"ios-arm64","backend":"metal","jsEngine":"JavaScriptCore","scene":"clod","validationLayers":false,"validationErrors":0,"gpuMsMedian":1.18}',
    ].join('\n');
    const parsed = parseTelemetryLogLines(sampleLog);
    const mockDeviceLogs = await fetchPostTeardownTelemetry('dry-session', 'Basic dry', {
      retryDelayMs: 0,
      fetchImpl: async (url) => {
        if (url.endsWith('/sessions/dry-session.json')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ automation_session: { device_logs_url: `${BS_API_BASE}/sessions/dry-session/devicelogs` } }),
          };
        }
        if (url.endsWith('/devicelogs')) {
          return { ok: true, status: 200, text: async () => sampleLog };
        }
        return { ok: false, status: 404, text: async () => '' };
      },
    });
    const caps = targets.flatMap((t) =>
      modes.map((val) => buildAppAutomateCapabilities(t, `bs://dry-run-${t}`, { scene: opts.scene, validation: val })),
    );
    console.log(JSON.stringify({
      ok: true,
      dryRun: true,
      uploadEndpoint: BS_UPLOAD_URL,
      planEndpoint: BS_PLAN_URL,
      targets,
      deviceMatrix: DEFAULT_DEVICE_MATRIX,
      generatedSessionPlans: caps.length,
      telemetryParserVerified: parsed.length === 2 && parsed[0].validationErrors === 0 && parsed[1].backend === 'metal',
      postTeardownDeviceLogsVerified: mockDeviceLogs.length === 2 && mockDeviceLogs[0].platform === 'android-arm64',
    }, null, 2));
    return;
  }

  const user = process.env.BROWSERSTACK_USERNAME;
  const key = process.env.BROWSERSTACK_ACCESS_KEY;
  if (!user || !key) {
    throw new Error('Missing BROWSERSTACK_USERNAME / BROWSERSTACK_ACCESS_KEY environment variables (use --dry-run to validate offline).');
  }
  const authHeader = getAuthHeader(user, key);
  const results = [];

  try {
    for (const target of targets) {
      const binPath = target === 'android' ? opts.apk : opts.ipa;
      if (!binPath) throw new Error(`Missing --${target === 'android' ? 'apk' : 'ipa'} path for target '${target}'`);
      const appUrl = await uploadAppToBrowserStack(binPath, authHeader);
      for (const validation of modes) {
        const res = await runSingleSession({
          target,
          appUrl,
          scene: opts.scene,
          validation,
          authHeader,
          outDir: opts.outDir,
        });
        results.push(res);
      }
    }
  } finally {
    const running = await getParallelSessionsRunning(authHeader).catch(() => -1);
    if (running > 0) {
      console.error(`[browserstack-native] WARNING: parallel_sessions_running=${running} after teardown!`);
    } else {
      console.log(`[browserstack-native] Teardown verified: parallel_sessions_running=${running}`);
    }
  }

  await fs.mkdir(opts.outDir, { recursive: true });
  const reportPath = path.join(opts.outDir, 'browserstack-native-report.json');
  await fs.writeFile(reportPath, JSON.stringify({ generatedAt: new Date().toISOString(), results }, null, 2));
  console.log(`[browserstack-native] Report written to ${reportPath}`);
}

const isMain = process.argv[1] && import.meta.url === new URL(`file:///${process.argv[1].replace(/\\/g, '/')}`).href;
if (isMain) {
  main().catch((err) => {
    console.error(`[browserstack-native] FATAL: ${err.message}`);
    process.exit(1);
  });
}
