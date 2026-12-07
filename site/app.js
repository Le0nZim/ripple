// RIPPLE website.
// 1. Points the main button at the installer for this computer, and the download links at the newest
//    installer release (vX.Y.Z tags; demo releases are skipped). Without JavaScript, or if GitHub cannot
//    be reached, the links still work: they use GitHub's "latest release".
// 2. Draws the tracking demo: a recording of jellyfish neurons (img/jellyfish.webp, 80 frames of 280 x 280
//    pixels) with the tracks RIPPLE made on it (img/demo-tracks.json): a loop in the hero, and a story in
//    "How it works" that scrolling plays like RIPPLE's frame slider.
// 3. Changes the app window in "Inside the app" as its text scrolls past.
// 4. Draws the benchmark chart: accuracy against the number of corrections, RIPTIDE and Full-Blend.
(function () {
  "use strict";

  /* ---------------------------------------------------------------- downloads */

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
      // Safari and Firefox do not say whether a Mac has an Apple or an Intel chip, and the
      // wrong installer does not run: offer both until the browser says which one it is.
      var primary = document.getElementById("primary-download");
      if (primary) {
        primary.href = "#download";
        primary.textContent = "Download for Mac";
      }
      if (navigator.userAgentData && navigator.userAgentData.getHighEntropyValues) {
        navigator.userAgentData.getHighEntropyValues(["architecture"]).then(function (v) {
          if (v.architecture === "x86") {
            recommend("mac-intel");
          } else if (v.architecture === "arm") {
            recommend("mac-arm");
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
          line.textContent = "Version " + best.tag_name.replace(/^v/i, "") +
            " is free and open source under the MIT License, and it runs on Windows, macOS and Linux.";
        }
        detect();  // the main button follows the updated links
      })
      .catch(function () {});
  }

  detect();
  useNewestRelease();

  /* ---------------------------------------------------------------- navigation */

  var nav = document.querySelector(".nav");
  function markScrolled() {
    if (nav) {
      nav.classList.toggle("is-scrolled", window.scrollY > 8);
    }
  }
  window.addEventListener("scroll", markScrolled, {passive: true});
  markScrolled();

  /* ---------------------------------------------------------------- inside the app */

  var win = document.querySelector(".window");
  var tourSteps = Array.prototype.slice.call(document.querySelectorAll(".tour-step"));
  if (win && tourSteps.length && "IntersectionObserver" in window) {
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) {
          var panel = e.target.getAttribute("data-panel");
          win.setAttribute("data-active", panel);
          document.documentElement.classList.add("tour-live");
          tourSteps.forEach(function (el) { el.classList.toggle("is-active", el === e.target); });
        }
      });
    }, {rootMargin: "-48% 0px -48% 0px"});
    tourSteps.forEach(function (el) { observer.observe(el); });
  }

  /* ---------------------------------------------------------------- benchmark chart */

  // Mean APP over 20 datasets (140 tracks) after 0 to 30 corrections, from RIPPLE's benchmark of 2026-12-06.
  var CURVES = {
    riptide: [0.491, 0.56, 0.578, 0.647, 0.686, 0.711, 0.737, 0.752, 0.778, 0.792, 0.806, 0.816, 0.825, 0.832,
      0.842, 0.852, 0.859, 0.864, 0.87, 0.872, 0.88, 0.886, 0.89, 0.894, 0.898, 0.902, 0.906, 0.909, 0.913, 0.917, 0.92],
    legacy: [0.352, 0.448, 0.513, 0.56, 0.594, 0.623, 0.651, 0.673, 0.695, 0.712, 0.726, 0.743, 0.758, 0.771,
      0.783, 0.794, 0.804, 0.814, 0.824, 0.831, 0.838, 0.845, 0.851, 0.857, 0.863, 0.868, 0.873, 0.878, 0.882, 0.887, 0.891]
  };

  function drawChart(fig) {
    var svgNS = "http://www.w3.org/2000/svg";
    var svg = fig.querySelector("svg.plot");
    var box0 = fig.querySelector(".plot-box");
    var tip = fig.querySelector(".tip");
    // Drawn at the size it is shown, so its text stays at its CSS size on phones too.
    var W = Math.round(clamp(box0.clientWidth || 640, 300, 720));
    var narrow = W < 520;
    var H = Math.round(clamp(W * 0.56, 230, 380));
    var L = narrow ? 60 : 56, R = narrow ? 10 : 132, T = narrow ? 26 : 18, B = 50;
    var x = function (k) { return L + k / 30 * (W - L - R); };
    var y = function (v) { return T + (1 - v) * (H - T - B); };
    while (svg.firstChild) {
      svg.removeChild(svg.firstChild);
    }
    function el(name, attrs, text) {
      var e = document.createElementNS(svgNS, name);
      Object.keys(attrs).forEach(function (a) { e.setAttribute(a, attrs[a]); });
      if (text != null) { e.textContent = text; }
      svg.appendChild(e);
      return e;
    }
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("width", W);
    svg.setAttribute("height", H);
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      el("line", {x1: L, x2: W - R, y1: y(v), y2: y(v), "class": v === 0 ? "axis" : "grid"});
      el("text", {x: L - 10, y: y(v) + 4, "class": "tick", "text-anchor": "end"}, v.toFixed(2));
    });
    (narrow ? [0, 10, 20, 30] : [0, 5, 10, 15, 20, 25, 30]).forEach(function (k) {
      el("text", {x: x(k), y: H - B + 20, "class": "tick", "text-anchor": "middle"}, String(k));
    });
    el("text", {x: L + (W - L - R) / 2, y: H - 8, "class": "axis-title", "text-anchor": "middle"},
      "Corrections per track");
    el("text", {x: 14, y: T + (H - T - B) / 2, "class": "axis-title", "text-anchor": "middle",
      transform: "rotate(-90 14 " + (T + (H - T - B) / 2) + ")"}, "Accuracy (APP)");
    // RIPTIDE after 10 corrections is about as accurate as Full-Blend after 16: a dotted connector
    // between the two curves, explained in the empty area below them (and in the caption).
    if (!narrow) {
      el("line", {x1: x(10), x2: x(16), y1: y(0.805), y2: y(0.805), "class": "note-line"});
      el("line", {x1: x(13), x2: x(16.6), y1: y(0.805) + 4, y2: y(0.6) - 13, "class": "note-line"});
      el("text", {x: x(16.8), y: y(0.6) - 4, "class": "note"}, "10 corrections with RIPTIDE give the");
      el("text", {x: x(16.8), y: y(0.6) + 13, "class": "note"}, "accuracy of 16 with Full-Blend.");
    }
    [["legacy", "s2", "Full-Blend (legacy)"], ["riptide", "s1", "RIPTIDE"]].forEach(function (s) {
      var pts = CURVES[s[0]].map(function (v, k) { return x(k).toFixed(1) + "," + y(v).toFixed(1); });
      el("polyline", {points: pts.join(" "), "class": "series " + s[1]});
      var end = y(CURVES[s[0]][30]);
      if (narrow) {
        el("text", {x: x(30), y: s[0] === "riptide" ? end - 10 : end + 30, "class": "label", "text-anchor": "end"}, s[2]);
      } else {
        el("text", {x: W - R + 8, y: end + (s[0] === "riptide" ? -4 : 12), "class": "label"}, s[2]);
      }
    });
    var cross = el("line", {y1: T, y2: H - B, "class": "cross", visibility: "hidden"});
    var dots = ["s1", "s2"].map(function (c) { return el("circle", {r: 4.5, "class": "dot " + c, visibility: "hidden"}); });
    function show(evt) {
      var box = svg.getBoundingClientRect();
      var px = (evt.clientX - box.left) / box.width * W;
      var k = clamp(Math.round((px - L) / (W - L - R) * 30), 0, 30);
      cross.setAttribute("x1", x(k));
      cross.setAttribute("x2", x(k));
      cross.setAttribute("visibility", "visible");
      [CURVES.riptide[k], CURVES.legacy[k]].forEach(function (v, i) {
        dots[i].setAttribute("cx", x(k));
        dots[i].setAttribute("cy", y(v));
        dots[i].setAttribute("visibility", "visible");
      });
      if (tip) {
        tip.innerHTML = "<b>After " + k + (k === 1 ? " correction" : " corrections") + "</b>" +
          "<span><i class=\"s1\"></i>RIPTIDE " + CURVES.riptide[k].toFixed(3) + "</span>" +
          "<span><i class=\"s2\"></i>Full-Blend " + CURVES.legacy[k].toFixed(3) + "</span>";
        tip.hidden = false;
        var left = x(k) / W * box.width;
        tip.style.left = Math.min(box.width - 170, Math.max(0, left + 12)) + "px";
        tip.style.top = (y(CURVES.legacy[k]) / H * box.height + 10) + "px";
      }
    }
    function hide() {
      cross.setAttribute("visibility", "hidden");
      dots.forEach(function (d) { d.setAttribute("visibility", "hidden"); });
      if (tip) { tip.hidden = true; }
    }
    svg.onpointermove = show;
    svg.onpointerleave = hide;
    var body = fig.querySelector("table tbody");
    if (body && !body.children.length) {
      [0, 1, 2, 3, 5, 10, 15, 20, 25, 30].forEach(function (k) {
        var row = document.createElement("tr");
        row.innerHTML = "<td>" + k + "</td><td>" + CURVES.riptide[k].toFixed(3) + "</td><td>" + CURVES.legacy[k].toFixed(3) + "</td>";
        body.appendChild(row);
      });
    }
  }

  var chartFigure = document.querySelector(".chart");
  if (chartFigure) {
    drawChart(chartFigure);
    var chartWidth = chartFigure.clientWidth, chartTimer = 0;
    window.addEventListener("resize", function () {
      clearTimeout(chartTimer);
      chartTimer = setTimeout(function () {
        if (chartFigure.clientWidth !== chartWidth) {
          chartWidth = chartFigure.clientWidth;
          drawChart(chartFigure);
        }
      }, 150);
    });
  }

  /* ---------------------------------------------------------------- demo */

  var TILE = 280, COLS = 10, FRAMES = 80;
  var COLORS = ["#3BE8D8", "#FFC23D", "#FF6B9A", "#8EA8FF", "#A7E05A", "#FF9447", "#C08BFF"];
  var DRIFT = 3;  // the fourth track: with the legacy style, one click drifted about 6 px by frame 77
  var LEGACY = "#E8EDF5";  // the legacy style's path and its dashed circle
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
  function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }

  // Position of a track at a fractional frame (RIPPLE's positions are whole pixels on whole frames).
  function at(pts, f) {
    var i = clamp(Math.floor(f), 0, pts.length - 1), j = Math.min(pts.length - 1, i + 1), a = f - i;
    var p = pts[i], q = pts[j] || p;
    if (!p) {
      return null;
    }
    return [p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a];
  }

  function drawReticle(svg) {
    if (!svg) {
      return;
    }
    var ns = "http://www.w3.org/2000/svg", parts = [];
    for (var k = 0; k < 120; k++) {
      var angle = k * Math.PI / 60, long = k % 10 === 0;
      var r1 = 99, r2 = long ? 92.5 : 96;
      parts.push("M" + (100 + r1 * Math.cos(angle)).toFixed(2) + " " + (100 + r1 * Math.sin(angle)).toFixed(2) +
                 "L" + (100 + r2 * Math.cos(angle)).toFixed(2) + " " + (100 + r2 * Math.sin(angle)).toFixed(2));
    }
    var path = document.createElementNS(ns, "path");
    path.setAttribute("d", parts.join(""));
    path.setAttribute("stroke", "rgba(59, 232, 216, 0.5)");
    path.setAttribute("stroke-width", "0.6");
    path.setAttribute("fill", "none");
    svg.appendChild(path);
  }

  function Scope(root, sprite) {
    this.root = root;
    this.sprite = sprite;
    this.canvas = root.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.bar = root.querySelector(".scalebar span");
    this.barLabel = root.querySelector(".scalebar b");
    this.um = 2.2;
    this.view = {cx: TILE / 2, cy: TILE / 2, zoom: 1};
    drawReticle(root.querySelector(".reticle"));
    this.resize();
  }

  Scope.prototype.resize = function () {
    var css = this.canvas.getBoundingClientRect().width || 400;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    var px = Math.max(64, Math.round(css * this.dpr));
    if (this.canvas.width !== px) {
      this.canvas.width = px;
      this.canvas.height = px;
    }
    this.css = css;
    this.s = px / TILE;
    this.setView(this.view.cx, this.view.cy, this.view.zoom);
  };

  // What part of the frame the eyepiece shows: a centre (in pixels of the recording) and a zoom.
  Scope.prototype.setView = function (cx, cy, zoom) {
    var half = TILE / (2 * zoom);
    this.view = {cx: clamp(cx, half, TILE - half), cy: clamp(cy, half, TILE - half), zoom: zoom, half: half};
    this.k = this.canvas.width / (2 * half);  // canvas pixels per pixel of the recording
    if (this.bar) {
      // A scale bar of 100, 50, 20, 10 or 5 µm, whichever is between 36 and 96 screen pixels long.
      var perUm = (this.css / (2 * half)) / this.um, length = 5;
      [100, 50, 20, 10, 5].some(function (l) { if (l * perUm <= 96) { length = l; return true; } return false; });
      this.bar.style.setProperty("--bar", (length * perUm).toFixed(1) + "px");
      if (this.barLabel && this.barLabel.textContent !== length + " µm") {
        this.barLabel.textContent = length + " µm";
      }
    }
  };

  // The recording at a fractional frame: the two nearest frames, blended.
  Scope.prototype.image = function (f) {
    var ctx = this.ctx, W = this.canvas.width, sprite = this.sprite, v = this.view;
    var i = clamp(Math.floor(f), 0, FRAMES - 1), j = Math.min(FRAMES - 1, i + 1), a = f - i;
    var x0 = v.cx - v.half, y0 = v.cy - v.half, size = 2 * v.half;
    ctx.globalAlpha = 1;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(sprite, (i % COLS) * TILE + x0, Math.floor(i / COLS) * TILE + y0, size, size, 0, 0, W, W);
    if (a > 0.02 && j !== i) {
      ctx.globalAlpha = a;
      ctx.drawImage(sprite, (j % COLS) * TILE + x0, Math.floor(j / COLS) * TILE + y0, size, size, 0, 0, W, W);
      ctx.globalAlpha = 1;
    }
  };

  Scope.prototype.xy = function (p) {
    var v = this.view;
    return [(p[0] + 0.5 - (v.cx - v.half)) * this.k, (p[1] + 0.5 - (v.cy - v.half)) * this.k];
  };

  // Marker sizes grow with the zoom, but less than the image does.
  Scope.prototype.unit = function () {
    return this.s * Math.sqrt(this.view.zoom);
  };

  // A track's path up to frame f; with a tail length, only the last frames, fading like a comet's tail.
  Scope.prototype.path = function (pts, f, color, tail, alpha) {
    var ctx = this.ctx, end = clamp(f, 0, pts.length - 1);
    var start = tail ? Math.max(0, end - tail) : 0;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.7 * this.dpr;
    if (!tail) {
      ctx.globalAlpha = alpha == null ? 0.85 : alpha;
      ctx.beginPath();
      var first = true;
      for (var k = 0; k <= Math.floor(end); k++) {
        if (!pts[k]) {
          continue;
        }
        var c = this.xy(pts[k]);
        if (first) { ctx.moveTo(c[0], c[1]); first = false; } else { ctx.lineTo(c[0], c[1]); }
      }
      var last = at(pts, end);
      if (last && !first) {
        var d = this.xy(last);
        ctx.lineTo(d[0], d[1]);
      }
      ctx.stroke();
    } else {
      for (var s = Math.floor(start); s < end; s++) {
        var p = at(pts, Math.max(start, s)), q = at(pts, Math.min(end, s + 1));
        if (!p || !q) {
          continue;
        }
        var age = (end - (s + 0.5)) / tail;
        ctx.globalAlpha = clamp(1 - age, 0, 1) * 0.9;
        var u = this.xy(p), v = this.xy(q);
        ctx.beginPath();
        ctx.moveTo(u[0], u[1]);
        ctx.lineTo(v[0], v[1]);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  };

  // A track's marker: a circle around the object, glowing like the fluorescence it follows.
  Scope.prototype.ring = function (p, color, opts) {
    if (!p) {
      return;
    }
    opts = opts || {};
    var ctx = this.ctx, c = this.xy(p), alpha = opts.alpha == null ? 1 : opts.alpha, r = 7 * this.unit();
    ctx.strokeStyle = color;
    if (opts.dash) {
      ctx.setLineDash([3.5 * this.dpr, 3 * this.dpr]);
    } else {
      ctx.globalAlpha = 0.22 * alpha;  // a soft halo under the ring (cheaper than a canvas shadow)
      ctx.lineWidth = 6.5 * this.dpr;
      ctx.beginPath();
      ctx.arc(c[0], c[1], r, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 2.2 * this.dpr;
    ctx.beginPath();
    ctx.arc(c[0], c[1], r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  };

  // A click: two rings spreading from where the pointer landed, like the ripples in RIPPLE's icon.
  Scope.prototype.ripple = function (p, t, color) {
    if (!p) {
      return;
    }
    var ctx = this.ctx, c = this.xy(p);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2 * this.dpr;
    [0, 0.28].forEach(function (delay) {
      var u = clamp((t - delay) / 0.72, 0, 1);
      if (u <= 0 || u >= 1) {
        return;
      }
      ctx.globalAlpha = (1 - u) * 0.95;
      ctx.beginPath();
      ctx.arc(c[0], c[1], (3 + 26 * ease(u)) * this.unit(), 0, Math.PI * 2);
      ctx.stroke();
    }, this);
    var dot = clamp(1 - t * 1.4, 0, 1);
    if (dot > 0) {
      ctx.globalAlpha = dot;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(c[0], c[1], 2.4 * this.dpr, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  };

  Scope.prototype.dim = function (alpha) {
    if (alpha <= 0) {
      return;
    }
    this.ctx.globalAlpha = alpha;
    this.ctx.fillStyle = "#03060C";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.ctx.globalAlpha = 1;
  };

  var heroRoot = document.querySelector('[data-demo="loop"]');
  var storyRoot = document.querySelector('[data-demo="story"]');
  if (!heroRoot && !storyRoot) {
    return;
  }

  var sprite = new Image();
  sprite.decoding = "async";
  var spriteReady = new Promise(function (resolve, reject) {
    sprite.onload = resolve;
    sprite.onerror = reject;
  });
  sprite.src = "img/jellyfish.webp";
  var dataReady = fetch("img/demo-tracks.json").then(function (r) { return r.json(); });

  Promise.all([spriteReady, dataReady]).then(function (results) {
    var data = results[1];
    var tracks = data.tracks;
    var hero = heroRoot ? new Scope(heroRoot, sprite) : null;
    var story = storyRoot ? new Scope(storyRoot, sprite) : null;
    if (data.umPerPixel) {
      [hero, story].forEach(function (s) { if (s) { s.um = data.umPerPixel; s.resize(); } });
    }

    fillReadout(tracks, data.umPerPixel || 2.2);

    /* --- the hero: the recording loops with every track and a comet's tail behind it --- */
    var heroFrame = reduceMotion ? 41 : 0;
    var heroReadout = document.querySelector(".frame-readout b");
    var shownFrame = -1;

    function drawHero(f) {
      hero.image(f);
      tracks.forEach(function (t, k) {
        hero.path(t.final, f, COLORS[k], 14);
        hero.ring(at(t.final, f), COLORS[k]);
      });
      hero.dim(clamp(f > FRAMES - 3 ? (f - (FRAMES - 3)) / 3 : f < 1 ? 1 - f : 0, 0, 1));  // a short fade where the loop restarts
      var whole = Math.floor(f) + 1;
      if (heroReadout && whole !== shownFrame) {
        heroReadout.textContent = whole;
        shownFrame = whole;
      }
    }

    var running = false, last = 0, visible = true;
    function tick(now) {
      if (!running) {
        return;
      }
      requestAnimationFrame(tick);
      if (last && now - last < 30) {
        return;  // about 30 drawings a second are plenty for a 10 frames-per-second recording
      }
      var dt = last ? Math.min(100, now - last) : 0;
      last = now;
      heroFrame = (heroFrame + dt / 100) % FRAMES;  // ten frames a second
      drawHero(heroFrame);
    }
    function play() {
      if (!running && !reduceMotion && visible && !document.hidden) {
        running = true;
        last = 0;
        requestAnimationFrame(tick);
      }
    }
    function pause() {
      running = false;
    }
    if (hero) {
      drawHero(heroFrame);
      if ("IntersectionObserver" in window) {
        new IntersectionObserver(function (entries) {
          visible = entries[0].isIntersecting;
          if (visible) { play(); } else { pause(); }
        }).observe(heroRoot);
      }
      document.addEventListener("visibilitychange", function () {
        if (document.hidden) { pause(); } else { play(); }
      });
      play();
    }

    /* --- the story: scrolling through the steps plays the recording --- */
    var steps = Array.prototype.slice.call(document.querySelectorAll(".steps .step"));
    var scrub = document.querySelector(".scrubber");
    var scrubLabel = scrub && scrub.querySelector(".scrub-label b");
    var ticksBox = scrub && scrub.querySelector(".scrub-ticks");
    var drift = tracks[DRIFT], driftColor = COLORS[DRIFT];
    var legacy = drift.legacy || drift.oneClick;
    // The frame where the legacy style's one-click track was furthest from the expert's annotation.
    var checkFrame = 0, worst = -1;
    legacy.forEach(function (p, k) {
      var q = drift.truth && drift.truth[k];
      if (p && q) {
        var e = Math.hypot(p[0] - q[0], p[1] - q[1]);
        if (e > worst) {
          worst = e;
          checkFrame = k;
        }
      }
    });
    var tickEls = [0].map(function (frame) {
      var el = document.createElement("i");
      el.style.left = (frame / (FRAMES - 1) * 100) + "%";
      el.style.setProperty("--tick", driftColor);
      if (ticksBox) {
        ticksBox.appendChild(el);
      }
      return el;
    });

    function setScrub(f, shownTicks) {
      if (!scrub) {
        return;
      }
      scrub.style.setProperty("--p", (f / (FRAMES - 1)).toFixed(4));
      if (scrubLabel) {
        scrubLabel.textContent = Math.round(f) + 1;
      }
      tickEls.forEach(function (el, k) { el.classList.toggle("is-on", shownTicks > k); });
    }

    var stage = document.querySelector(".stage");
    var stacked = window.matchMedia("(max-width: 820px)");
    function position() {
      var mid = window.innerHeight * 0.5;
      if (stage && stacked.matches) {
        mid = (stage.getBoundingClientRect().bottom + window.innerHeight) / 2;
      }
      for (var i = 0; i < steps.length; i++) {
        var r = steps[i].getBoundingClientRect();
        if (mid < r.top) {
          return i;
        }
        if (mid <= r.bottom) {
          return i + (mid - r.top) / r.height;
        }
      }
      return steps.length - 0.0001;
    }

    var activeStep = -1;
    function drawStory() {
      var p = position();
      var i = clamp(Math.floor(p), 0, steps.length - 1), t = clamp(p - i, 0, 1);
      if (i !== activeStep) {
        document.documentElement.classList.add("story-live");
        steps.forEach(function (el, k) { el.classList.toggle("is-active", k === i); });
        activeStep = i;
      }
      var f = 0, ticks = 0;
      story.setView(TILE / 2, TILE / 2, 1);
      if (i === 0) {
        // The recording plays as the first step scrolls past.
        f = ease(t) * (FRAMES - 1);
        story.image(f);
      } else if (i === 1) {
        // The click, then the track grows frame by frame.
        var seedEnd = 0.16;
        ticks = 1;
        if (t < seedEnd) {
          story.image(0);
          story.ripple(drift.oneClick[0], t / seedEnd, "#FFFFFF");
          story.ring(drift.oneClick[0], driftColor, {alpha: clamp((t / seedEnd - 0.35) * 2, 0, 1)});
        } else {
          f = (t - seedEnd) / (1 - seedEnd) * (FRAMES - 1);
          story.image(f);
          story.path(drift.oneClick, f, driftColor);
          story.ring(at(drift.oneClick, f), driftColor);
        }
      } else if (i === 2) {
        // The frame where the legacy style drifted furthest: its position (dashed) against RIPTIDE's
        // (solid), both from the same single click.
        f = checkFrame;
        var a = legacy[f], b = drift.final[f];
        var zin = ease(clamp(t / 0.2, 0, 1)), zout = ease(clamp((t - 0.82) / 0.18, 0, 1));
        var z = zin * (1 - zout);
        story.setView(TILE / 2 + ((a[0] + b[0]) / 2 + 0.5 - TILE / 2) * z,
                      TILE / 2 + ((a[1] + b[1]) / 2 + 0.5 - TILE / 2) * z, 1 + 2.4 * z);
        story.image(f);
        var legacyIn = clamp((t - 0.1) / 0.14, 0, 1), riptideIn = clamp((t - 0.38) / 0.14, 0, 1);
        if (legacyIn > 0) {
          story.path(legacy, f, LEGACY, 0, 0.5 * legacyIn);
          story.ring(a, LEGACY, {dash: true, alpha: legacyIn});
        }
        if (riptideIn > 0) {
          story.path(drift.final, f, driftColor, 0, 0.85 * riptideIn);
          story.ring(b, driftColor, {alpha: riptideIn});
        }
        ticks = 1;
      } else {
        // Every neuron, with the whole path each track has taken so far.
        f = ease(t) * (FRAMES - 1);
        story.image(f);
        tracks.forEach(function (tk, k) {
          story.path(tk.final, f, COLORS[k], 0, 0.75);
          story.ring(at(tk.final, f), COLORS[k]);
        });
        ticks = 1;
      }
      setScrub(f, ticks);
    }

    var queued = false;
    function requestStory() {
      if (!queued) {
        queued = true;
        requestAnimationFrame(function () {
          queued = false;
          drawStory();
        });
      }
    }
    if (story) {
      drawStory();
      window.addEventListener("scroll", requestStory, {passive: true});
    }

    window.addEventListener("resize", function () {
      if (hero) { hero.resize(); drawHero(heroFrame); }
      if (story) { story.resize(); requestStory(); }
    });

    document.documentElement.classList.add("is-ready");
  }).catch(function () {
    document.documentElement.classList.add("is-ready");
  });

  function fillReadout(tracks, um) {
    var list = document.querySelector(".readout");
    if (!list) {
      return;
    }
    tracks.forEach(function (t, k) {
      var length = 0;
      for (var f = 1; f < t.final.length; f++) {
        var p = t.final[f - 1], q = t.final[f];
        if (p && q) {
          length += Math.hypot(q[0] - p[0], q[1] - p[1]);
        }
      }
      var li = document.createElement("li");
      li.innerHTML = '<i style="--c:' + COLORS[k] + '"></i><span>Track ' + (k + 1) + '</span> <b>' +
        (length * um).toFixed(1) + ' µm</b>';
      list.appendChild(li);
    });
  }

})();
