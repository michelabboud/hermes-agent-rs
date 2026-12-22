/* Hermes dashboard second-window handoff (plan 06-W2).
 *
 * Single file, mode-switched, no modules or build step:
 *
 * Mode rule: child iff `location.pathname === "/webapp/window"`.
 * Otherwise launcher iff the SPA bootstrap marker is present
 * (`window.__HERMES_DASHBOARD_EMBEDDED_CHAT__ === true`, injected
 * by `dashboard_index_response` in both off and gated branches)
 * and the dashboard carries Browser/off-mode credentials (a
 * non-empty `__HERMES_SESSION_TOKEN__` in off mode, or
 * `__HERMES_AUTH_REQUIRED__ === true` in gated mode, where the
 * session cookies authorize the ticket mint). Inert everywhere
 * else: no button, no channel, no network.
 *
 * Credentials ride same-origin cookies/fetch on both sides; this
 * script never touches tokens except to store the redeemed child
 * token in `sessionStorage` (off mode). Nothing credentialed
 * goes into window names, history, or URLs: the ticket crosses
 * the `BroadcastChannel` only, and the child's `#channel=<uuid>`
 * fragment is cleared with `history.replaceState` immediately.
 */
(function () {
  "use strict";

  var CHILD_PATH = "/webapp/window";
  var CHANNEL_PREFIX = "hermes.webapp.window:";
  var HANDOFF_TIMEOUT_MS = 30000;
  var TICKET_BYTES = 43;
  var MAX_TICKET_LEN = 256;

  var EXPIRED_TEXT =
    "This window link expired. Open a new window from the original tab.";
  var UNAUTHORIZED_TEXT =
    "Open this window from an authorized Hermes Webapp tab.";
  var STORAGE_TEXT =
    "This window could not save its session. Open a new window from the original tab.";
  var LAUNCH_TIMEOUT_TEXT =
    "Could not open the new window. Allow popups for this dashboard and try again.";
  var LAUNCH_FAILED_TEXT =
    "The new window could not authorize. Try opening it again.";
  var MINT_FAILED_TEXT =
    "Could not authorize the new window. Try again.";

  var UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  var TICKET_RE = /^[A-Za-z0-9_-]{43}$/;
  var SINGLE_SLASH_RE = /^\/(?!\/)/;

  function isUuid(value) {
    return typeof value === "string" && UUID_RE.test(value);
  }

  /* Same-origin path shape: a single leading slash, never
   * protocol-relative (`//host`), never a backslash. The values
   * come from our own `location`, so origin is by construction;
   * the shape check keeps odd values out of the channel. */
  function safePath(value, fallback) {
    if (
      typeof value !== "string" ||
      !SINGLE_SLASH_RE.test(value) ||
      value.indexOf("\\") !== -1
    ) {
      return fallback;
    }
    return value;
  }

  function safeSearch(value) {
    if (typeof value !== "string") return "";
    if (value === "" || value.charAt(0) === "?") return value;
    return "";
  }

  function safeHash(value) {
    if (typeof value !== "string") return "";
    if (value === "" || value.charAt(0) === "#") return value;
    return "";
  }

  /* Strict navigation target for the child: origin-equal, single
   * leading slash, no credentials. Returns a relative URL (which
   * cannot leave the origin) or "/" on anything suspicious. */
  function safeTarget(origin, path, search, hash) {
    if (safePath(path, null) === null) return "/";
    if (typeof search !== "string" || (search !== "" && search.charAt(0) !== "?")) {
      return "/";
    }
    if (typeof hash !== "string" || (hash !== "" && hash.charAt(0) !== "#")) {
      return "/";
    }
    var url;
    try {
      url = new URL(path + search + hash, origin);
    } catch (err) {
      return "/";
    }
    if (url.origin !== origin) return "/";
    if (url.username !== "" || url.password !== "") return "/";
    if (!SINGLE_SLASH_RE.test(url.pathname)) return "/";
    return url.pathname + url.search + url.hash;
  }

  function openChannel(id) {
    if (typeof BroadcastChannel === "undefined") return null;
    try {
      return new BroadcastChannel(CHANNEL_PREFIX + id);
    } catch (err) {
      return null;
    }
  }

  function closeChannel(channel) {
    if (!channel) return;
    try {
      channel.close();
    } catch (err) {
      /* Already gone; nothing to do. */
    }
  }

  /* ---------------- child ---------------- */

  function childStatus(text) {
    try {
      var el = document.getElementById("hermes-window-status");
      if (el) el.textContent = text;
    } catch (err) {
      /* The static shell text stays as the readable state. */
    }
  }

  function runChild() {
    /* Capture the fragment, then clear it immediately so the
     * channel id never lingers in history. */
    var hash = "";
    try {
      hash = window.location.hash || "";
      window.history.replaceState(
        null,
        "",
        window.location.pathname + window.location.search
      );
    } catch (err) {
      childStatus(UNAUTHORIZED_TEXT);
      return;
    }
    var id =
      hash.indexOf("#channel=") === 0 ? hash.slice("#channel=".length) : "";
    if (!isUuid(id)) {
      childStatus(UNAUTHORIZED_TEXT);
      return;
    }
    var channel = openChannel(id);
    if (!channel) {
      childStatus(UNAUTHORIZED_TEXT);
      return;
    }

    var settled = false;
    var consumed = false;
    var timer = 0;

    function fail(text) {
      if (settled) return;
      settled = true;
      if (timer) window.clearTimeout(timer);
      childStatus(text);
      try {
        channel.postMessage({ type: "error" });
      } catch (err) {
        /* The launcher times out on its own. */
      }
      closeChannel(channel);
    }

    function done(target) {
      if (settled) return;
      settled = true;
      if (timer) window.clearTimeout(timer);
      try {
        channel.postMessage({ type: "done" });
      } catch (err) {
        /* Navigation still proceeds. */
      }
      closeChannel(channel);
      window.location.replace(target);
    }

    timer = window.setTimeout(function () {
      fail(EXPIRED_TEXT);
    }, HANDOFF_TIMEOUT_MS);

    channel.onmessage = function (event) {
      if (settled || consumed) return;
      var data = event && event.data;
      /* Exactly one valid ticket message is processed; anything
       * malformed is ignored and the wait continues until the
       * timeout, which reports the same expired text. */
      if (!data || data.type !== "ticket") return;
      if (
        typeof data.ticket !== "string" ||
        data.ticket === "" ||
        data.ticket.length > MAX_TICKET_LEN
      ) {
        return;
      }
      consumed = true;
      /* A fresh 30 s window covers the redeem itself, so a hung
       * fetch still lands on the expired text. */
      if (timer) window.clearTimeout(timer);
      timer = window.setTimeout(function () {
        fail(EXPIRED_TEXT);
      }, HANDOFF_TIMEOUT_MS);
      redeem(data);
    };

    function redeem(data) {
      var ticket = data.ticket;
      window
        .fetch("/webapp/window-session", {
          method: "POST",
          credentials: "same-origin",
          headers: { "X-Hermes-Window-Ticket": ticket },
        })
        .then(function (resp) {
          if (!resp.ok) throw new Error("redeem refused");
          return resp.json();
        })
        .then(function (body) {
          if (!body || typeof body !== "object") throw new Error("bad reply");
          if (typeof body.token === "string" && body.token !== "") {
            /* Off mode: the dashboard token lives in
             * sessionStorage under the pinned upstream key. */
            var key =
              "hermes.webapp.session.v1:" +
              JSON.stringify([window.location.origin, ""]);
            try {
              window.sessionStorage.setItem(key, body.token);
            } catch (err) {
              fail(STORAGE_TEXT);
              return;
            }
          } else if (body.ok !== true) {
            throw new Error("bad reply");
          }
          /* Gated mode leaves credentials in cookies. */
          done(
            safeTarget(window.location.origin, data.path, data.search, data.hash)
          );
        })
        .catch(function () {
          fail(EXPIRED_TEXT);
        });
    }

    try {
      channel.postMessage({ type: "ready" });
    } catch (err) {
      fail(EXPIRED_TEXT);
    }
  }

  /* ---------------- launcher ---------------- */

  function launcherActive() {
    if (typeof window.__HERMES_DASHBOARD_EMBEDDED_CHAT__ === "undefined") {
      return false;
    }
    if (window.__HERMES_DASHBOARD_EMBEDDED_CHAT__ !== true) return false;
    /* Off mode boots a session token; gated mode boots the
     * auth-required flag and authorizes through cookies. */
    if (
      typeof window.__HERMES_SESSION_TOKEN__ === "string" &&
      window.__HERMES_SESSION_TOKEN__ !== ""
    ) {
      return true;
    }
    return window.__HERMES_AUTH_REQUIRED__ === true;
  }

  function runLauncher() {
    if (!launcherActive()) return;
    if (!document.body) return;

    var wrap = document.createElement("div");
    wrap.setAttribute("id", "hermes-window-launch");
    wrap.setAttribute(
      "style",
      "position:fixed;right:12px;bottom:12px;z-index:2147483647;" +
        "display:flex;flex-direction:column;gap:6px;align-items:flex-end;"
    );
    var button = document.createElement("button");
    button.setAttribute("type", "button");
    button.textContent = "Open in new window";
    button.setAttribute(
      "style",
      "font-size:12px;padding:6px 10px;cursor:pointer;"
    );
    var status = document.createElement("span");
    status.setAttribute("role", "status");
    status.setAttribute(
      "style",
      "font-size:12px;max-width:280px;text-align:right;display:none;"
    );
    wrap.appendChild(status);
    wrap.appendChild(button);
    document.body.appendChild(wrap);

    var pending = false;

    function showError(text) {
      status.textContent = text;
      status.style.display = "inline";
    }

    function clearError() {
      status.textContent = "";
      status.style.display = "none";
    }

    button.addEventListener("click", function () {
      if (pending) return;
      pending = true;
      button.disabled = true;
      clearError();
      var channel = null;
      var timer = 0;
      var minted = false;

      function cleanup() {
        if (timer) window.clearTimeout(timer);
        closeChannel(channel);
        channel = null;
        pending = false;
        button.disabled = false;
      }

      function fail(text) {
        showError(text);
        cleanup();
      }

      /* One 30 s window covers ready, mint, and the child's
       * done/error; anything slower reports and closes. */
      timer = window.setTimeout(function () {
        fail(LAUNCH_TIMEOUT_TEXT);
      }, HANDOFF_TIMEOUT_MS);

      var id = "";
      try {
        if (
          !window.crypto ||
          typeof window.crypto.randomUUID !== "function"
        ) {
          throw new Error("no uuid");
        }
        id = window.crypto.randomUUID();
        if (!isUuid(id)) throw new Error("bad uuid");
      } catch (err) {
        fail(MINT_FAILED_TEXT);
        return;
      }

      /* Synchronously from the click, with `noopener`: the
       * return value is always null this way, so success is
       * judged by the ready message or the timeout alone.
       * Popup-blocked and opened are indistinguishable here;
       * both resolve through the same wait. */
      try {
        window.open(CHILD_PATH + "#channel=" + id, "_blank", "noopener");
      } catch (err) {
        fail(LAUNCH_TIMEOUT_TEXT);
        return;
      }

      channel = openChannel(id);
      if (!channel) {
        fail(MINT_FAILED_TEXT);
        return;
      }

      channel.onmessage = function (event) {
        var data = event && event.data;
        if (!data || typeof data.type !== "string") return;
        if (data.type === "done") {
          cleanup();
          return;
        }
        if (data.type === "error") {
          fail(LAUNCH_FAILED_TEXT);
          return;
        }
        if (data.type !== "ready" || minted) return;
        minted = true;
        /* Cookies carry auth in both modes; the JS never
         * touches tokens. */
        window
          .fetch("/api/webapp/window-ticket", {
            method: "POST",
            credentials: "same-origin",
          })
          .then(function (resp) {
            if (!resp.ok) throw new Error("mint refused");
            return resp.json();
          })
          .then(function (body) {
            var ticket =
              body && typeof body === "object" ? body.ticket : null;
            /* Our own mint contract (W1) is a 43-char opaque
             * nonce; anything else is never sent. */
            if (typeof ticket !== "string" || !TICKET_RE.test(ticket)) {
              throw new Error("bad ticket");
            }
            channel.postMessage({
              type: "ticket",
              ticket: ticket,
              path: safePath(window.location.pathname, "/"),
              search: safeSearch(window.location.search),
              hash: safeHash(window.location.hash),
            });
          })
          .catch(function () {
            /* The child times out with its own expired text;
             * the dashboard itself stays usable. */
            fail(MINT_FAILED_TEXT);
          });
      };
    });
  }

  /* ---------------- mode switch ---------------- */

  try {
    if (window.location.pathname === CHILD_PATH) {
      runChild();
    } else if (
      window.__HERMES_DASHBOARD_EMBEDDED_CHAT__ === true
    ) {
      runLauncher();
    }
    /* Inert everywhere else. */
  } catch (err) {
    /* Launcher failures never break the main dashboard; the
     * child keeps its static readable text. */
  }
})();
