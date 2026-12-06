// Points the main button at the installer for this computer, and the download links at the
// newest installer release (vX.Y.Z tags; demo releases are skipped). Without JavaScript, or
// if GitHub cannot be reached, the links still work: they use GitHub's "latest release".
(function () {
  "use strict";

  var REPO = "Le0nZim/ripple";
  var labels = {
    "windows": "Download for Windows",
    "mac-arm": "Download for Mac (Apple Silicon)",
    "mac-intel": "Download for Mac (Intel)",
    "linux": "Download for Linux (.deb)"
  };

  function card(os) {
    return document.querySelector('.card[data-os="' + os + '"]');
  }

  function recommend(os) {
    var c = card(os);
    var primary = document.getElementById("primary-download");
    if (!c || !primary) {
      return;
    }
    document.querySelectorAll(".card.recommended").forEach(function (el) { el.classList.remove("recommended"); });
    c.classList.add("recommended");
    primary.href = c.querySelector("a[data-asset]").href;
    primary.textContent = labels[os];
  }

  function detect() {
    var ua = navigator.userAgent || "";
    var platform = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "";
    if (/Win/i.test(platform) || /Windows/i.test(ua)) {
      recommend("windows");
    } else if (/Mac/i.test(platform) || /Macintosh/i.test(ua)) {
      recommend("mac-arm");  // most Macs sold since 2021; refined below where the browser says
      if (navigator.userAgentData && navigator.userAgentData.getHighEntropyValues) {
        navigator.userAgentData.getHighEntropyValues(["architecture"]).then(function (v) {
          if (v.architecture === "x86") {
            recommend("mac-intel");
          }
        }).catch(function () {});
      }
    } else if (/Linux/i.test(platform) && !/Android/i.test(ua)) {
      recommend("linux");
    }
  }

  function versionNumbers(tag) {
    return tag.replace(/^v/i, "").split(".").map(function (n) { return parseInt(n, 10) || 0; });
  }

  function newer(a, b) {
    var x = versionNumbers(a), y = versionNumbers(b);
    for (var i = 0; i < Math.max(x.length, y.length); i++) {
      var p = x[i] || 0, q = y[i] || 0;
      if (p !== q) {
        return p > q;
      }
    }
    return false;
  }

  function useNewestRelease() {
    if (!window.fetch) {
      return;
    }
    fetch("https://api.github.com/repos/" + REPO + "/releases?per_page=30", {headers: {"Accept": "application/vnd.github+json"}})
      .then(function (r) { return r.ok ? r.json() : []; })
      .then(function (releases) {
        var best = null;
        releases.forEach(function (r) {
          if (!r.draft && !r.prerelease && /^v?\d+(\.\d+)*$/i.test(r.tag_name) && (!best || newer(r.tag_name, best.tag_name))) {
            best = r;
          }
        });
        if (!best) {
          return;
        }
        var assets = {};
        best.assets.forEach(function (a) { assets[a.name] = a.browser_download_url; });
        document.querySelectorAll("a[data-asset]").forEach(function (a) {
          var url = assets[a.getAttribute("data-asset")];
          if (url) {
            a.href = url;
          }
        });
        var page = document.getElementById("release-page");
        if (page) {
          page.href = best.html_url;
        }
        var line = document.getElementById("version-line");
        if (line) {
          line.textContent = "Version " + best.tag_name.replace(/^v/i, "") + " · free and open source (MIT) · Windows, macOS and Linux.";
        }
        detect();  // the main button follows the updated links
      })
      .catch(function () {});
  }

  detect();
  useNewestRelease();
})();
