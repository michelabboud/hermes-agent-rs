"use strict";

const POLL_INTERVAL_MS = 2000;
const REQUEST_TIMEOUT_MS = 5000;

const el = {};
[
  "overallStatus", "lastUpdated", "liveToggle", "refreshButton",
  "errorBanner", "errorMessage", "retryButton",
  "overviewSummary", "cardOverall", "cardOverallDetail", "cardGatewayState",
  "cardDashboard", "cardPlatformCounts", "cardPlatformDetail",
  "factPid", "factStarted", "factUptime", "factVersion", "factHome",
  "countInflight", "countReceived", "countCompleted", "countFailures",
  "platformSummary", "platformsBody", "platformsEmpty",
  "copyButton", "downloadButton", "dataActionStatus", "rawStatus",
].forEach((id) => { el[id] = document.getElementById(id); });

let lastPayload = null;
let lastJson = "";
let pollTimer = null;
let inFlight = null;
let stale = false;

function setBadge(node, value) {
  const text = value === undefined || value === null ? "—" : String(value);
  node.textContent = text;
  node.dataset.state = text.toLowerCase();
}

function formatUptime(totalSeconds) {
  const seconds = Math.max(0, Math.floor(Number(totalSeconds) || 0));
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = seconds % 60;
  const pad = (n) => String(n).padStart(2, "0");
  if (days > 0) return `${days}d ${pad(hours)}h ${pad(minutes)}m`;
  if (hours > 0) return `${hours}h ${pad(minutes)}m ${pad(secs)}s`;
  if (minutes > 0) return `${minutes}m ${pad(secs)}s`;
  return `${secs}s`;
}

function formatTimestamp(unixSeconds) {
  const value = Number(unixSeconds);
  if (!Number.isFinite(value) || value <= 0) return "—";
  return new Date(value * 1000).toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric",
    hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}

function numberText(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toLocaleString() : "—";
}

function renderPlatforms(platforms) {
  const names = Object.keys(platforms || {}).sort();
  el.platformsBody.replaceChildren();
  el.platformsEmpty.hidden = names.length > 0;
  for (const name of names) {
    const row = document.createElement("tr");
    const nameCell = document.createElement("td");
    nameCell.textContent = name;
    const stateCell = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "badge";
    setBadge(badge, platforms[name]);
    stateCell.appendChild(badge);
    row.append(nameCell, stateCell);
    el.platformsBody.appendChild(row);
  }
  return names.length;
}

function render(payload) {
  lastPayload = payload;
  lastJson = JSON.stringify(payload, null, 2);
  const components = payload.components || {};

  setBadge(el.overallStatus, payload.status);
  setBadge(el.cardOverall, payload.status);
  el.cardOverallDetail.textContent = payload.gateway_running
    ? "Gateway process is serving."
    : "Gateway process is not serving.";
  el.overviewSummary.textContent = payload.status === "ok"
    ? "All reported components are healthy."
    : "One or more components need attention.";

  el.cardGatewayState.textContent = payload.gateway_state || "—";
  setBadge(el.cardDashboard, components.dashboard?.status || "ok");

  const counts = components.platforms || {};
  const configured = Number(counts.configured ?? 0);
  const connected = Number(counts.connected ?? 0);
  el.cardPlatformCounts.textContent = `${connected} of ${configured}`;
  el.cardPlatformDetail.textContent = configured === 0
    ? "No adapters are configured."
    : `${configured - connected} adapter${configured - connected === 1 ? "" : "s"} not connected.`;

  el.factPid.textContent = payload.pid ?? "—";
  el.factStarted.textContent = formatTimestamp(payload.started_at_unix_s);
  el.factUptime.textContent = formatUptime(payload.uptime_s);
  el.factVersion.textContent = payload.version || "—";
  el.factHome.textContent = payload.home || "—";
  el.countInflight.textContent = numberText(payload.inflight);
  el.countReceived.textContent = numberText(payload.received);
  el.countCompleted.textContent = numberText(payload.completed);
  el.countFailures.textContent = numberText(payload.handler_failures);

  const platformCount = renderPlatforms(payload.platforms || {});
  el.platformSummary.textContent = platformCount === 0
    ? "Adapter states reported by this process."
    : `${platformCount} adapter${platformCount === 1 ? "" : "s"} reporting state.`;

  el.rawStatus.textContent = lastJson;
}

function setLastUpdated(kind) {
  const time = new Date().toLocaleTimeString(undefined, {
    hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
  const suffix = kind === "stale" ? "stale" : (el.liveToggle.checked ? "live" : "paused");
  el.lastUpdated.textContent = `Updated ${time} · ${suffix}`;
}

function showError(error) {
  stale = lastPayload !== null;
  if (lastPayload) setBadge(el.overallStatus, "stale");
  el.errorMessage.textContent = error?.message || "The daemon did not return status.";
  el.errorBanner.hidden = false;
  setLastUpdated("stale");
}

function hideError() {
  stale = false;
  el.errorBanner.hidden = true;
  el.errorMessage.textContent = "";
}

function scheduleNext() {
  window.clearTimeout(pollTimer);
  if (!el.liveToggle.checked) return;
  pollTimer = window.setTimeout(() => { void refreshStatus(); }, POLL_INTERVAL_MS);
}

async function refreshStatus() {
  if (inFlight) return inFlight;
  inFlight = (async () => {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    el.refreshButton.disabled = true;
    try {
      const response = await fetch("/api/status", {
        signal: controller.signal,
        cache: "no-store",
        headers: { Accept: "application/json" },
      });
      if (!response.ok) throw new Error(`HTTP ${response.status} from /api/status`);
      const payload = await response.json();
      render(payload);
      hideError();
      setLastUpdated("live");
    } catch (error) {
      if (error?.name !== "AbortError" || !controller.signal.aborted) {
        showError(error);
      } else {
        showError(new Error("Status request timed out after 5 seconds."));
      }
    } finally {
      window.clearTimeout(timeout);
      el.refreshButton.disabled = false;
      inFlight = null;
      scheduleNext();
    }
  })();
  return inFlight;
}

function announceAction(message) {
  el.dataActionStatus.textContent = message;
  window.setTimeout(() => {
    if (el.dataActionStatus.textContent === message) {
      el.dataActionStatus.textContent = "";
    }
  }, 4000);
}

async function copyStatusJson() {
  if (!lastJson) {
    announceAction("No status has loaded yet.");
    return;
  }
  try {
    await navigator.clipboard.writeText(lastJson);
    announceAction("Status JSON copied.");
  } catch {
    const area = document.createElement("textarea");
    area.value = lastJson;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      const copied = document.execCommand("copy");
      announceAction(copied ? "Status JSON copied." : "Copy failed; select the JSON and copy it manually.");
    } finally {
      area.remove();
    }
  }
}

function downloadStatusJson() {
  if (!lastJson) {
    announceAction("No status has loaded yet.");
    return;
  }
  const blob = new Blob([lastJson], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "hermes-status.json";
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  announceAction("Status JSON downloaded.");
}

el.refreshButton.addEventListener("click", () => { void refreshStatus(); });
el.retryButton.addEventListener("click", () => { void refreshStatus(); });
el.copyButton.addEventListener("click", () => { void copyStatusJson(); });
el.downloadButton.addEventListener("click", downloadStatusJson);
el.liveToggle.addEventListener("change", () => {
  if (el.liveToggle.checked) {
    void refreshStatus();
  } else {
    window.clearTimeout(pollTimer);
    setLastUpdated("paused");
  }
});

void refreshStatus();

