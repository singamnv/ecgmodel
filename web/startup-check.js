/*
 * Startup check. A plain script (not a module) in old-style JavaScript, so it also runs in
 * browsers that cannot run the app at all.
 *
 * app.js sets data-app="started" on the <html> element as its first step. If that has not
 * happened shortly after the page finished loading (a script file is missing or blocked, or
 * the browser does not support JavaScript modules), this script says so. Without it the page
 * would show "Starting" forever.
 *
 * It lives in its own file because the Content-Security-Policy of the server forbids inline
 * scripts. In index.html its tag stands before the tag of app.js. Deferred scripts and module
 * scripts run in the order of their tags, so behind app.js this script would wait for app.js
 * and all its imports, and a download that never ends would keep it from ever running.
 *
 * If app.js arrives after the message was shown (a very slow connection), the app starts as
 * usual and removes the message.
 */
(function () {
  "use strict";
  var AFTER_LOAD_MS = 3000; // grace period after the load event
  var HARD_LIMIT_MS = 30000; // counted from now; a script download that hangs also holds back the load event
  var done = false;

  function check() {
    if (done) return;
    done = true;
    if (document.documentElement.getAttribute("data-app") === "started") return;
    document.documentElement.setAttribute("data-state", "error");
    var status = document.getElementById("status-text");
    if (status) status.textContent = "Could not start";
    var box = document.getElementById("error");
    if (box) {
      box.textContent =
        "The app could not start. A script file did not load, or this browser is too old to run it. " +
        "Reload the page. If that does not help, use a current version of Chrome, Edge, Firefox, or Safari.";
      box.removeAttribute("hidden");
    }
  }

  window.addEventListener("load", function () {
    setTimeout(check, AFTER_LOAD_MS);
  });
  setTimeout(check, HARD_LIMIT_MS);
})();
