/* OpenEmbodied Harness Atlas: shared behaviour. Every page is complete without this script;
   it adds the theme switch, the section rail, copy buttons on code blocks, and the hover lens on the map.
   The English and Chinese editions share this file; the page's lang attribute picks the strings. */
(function () {
  "use strict";

  var ZH = (document.documentElement.lang || "").toLowerCase().indexOf("zh") === 0;
  var T = ZH ? {
    rail: "本页内容", copy: "复制", copied: "已复制", copyFail: "请手动选择后复制",
    open: "打开页面 →", writing: "这一页还在写。",
    dark: "深色", light: "浅色", toDark: "切换到深色主题", toLight: "切换到浅色主题"
  } : {
    rail: "On this page", copy: "Copy", copied: "Copied", copyFail: "Select and copy",
    open: "Open page →", writing: "This page is being written.",
    dark: "Dark", light: "Light", toDark: "Switch to the dark theme", toLight: "Switch to the light theme"
  };
  var THEME_KEY = "oeh-atlas-theme";

  /* Theme switch: a button in the top bar. The choice is kept in this browser; atlas-theme.js applies it on load. */
  function addThemeSwitch() {
    var bar = document.querySelector(".bar");
    if (!bar) return;
    var root = document.documentElement;
    var mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    function current() { return root.getAttribute("data-theme") || (mq && mq.matches ? "dark" : "light"); }
    var b = document.createElement("button");
    b.type = "button";
    b.className = "theme";
    function paint() {
      var next = current() === "dark" ? "light" : "dark";
      b.textContent = next === "dark" ? T.dark : T.light;
      b.setAttribute("aria-label", next === "dark" ? T.toDark : T.toLight);
      b.setAttribute("data-next", next);
    }
    b.addEventListener("click", function () {
      var next = current() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem(THEME_KEY, next); } catch (e) { /* the choice then lasts for this page only */ }
      paint();
    });
    if (mq && mq.addEventListener) mq.addEventListener("change", paint);
    paint();
    bar.insertBefore(b, bar.querySelector(".tomap"));
  }

  /* Language link: keep the reader on the same section when switching edition. */
  function keepSection() {
    var a = document.querySelector(".bar .lang");
    if (!a) return;
    var base = a.getAttribute("href").split("#")[0];
    a.addEventListener("click", function () { if (location.hash) a.setAttribute("href", base + location.hash); });
  }

  /* Section rail: one entry per <h2> in <main>, the current one marked while scrolling. */
  function buildRail() {
    var rail = document.querySelector(".rail");
    var heads = Array.prototype.slice.call(document.querySelectorAll("main h2"));
    if (!rail || heads.length < 3) { if (rail) rail.remove(); return; }
    var list = document.createElement("ol");
    var links = heads.map(function (h, i) {
      if (!h.id) h.id = "s" + (i + 1);
      var li = document.createElement("li");
      var a = document.createElement("a");
      a.href = "#" + h.id;
      a.textContent = h.textContent;
      li.appendChild(a);
      list.appendChild(li);
      return a;
    });
    var label = document.createElement("p");
    label.textContent = T.rail;
    rail.appendChild(label);
    rail.appendChild(list);
    if (!("IntersectionObserver" in window)) return;
    var seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        var at = heads.indexOf(e.target);
        links.forEach(function (a, i) { a.classList.toggle("on", i === at); });
      });
    }, { rootMargin: "0px 0px -70% 0px" });
    heads.forEach(function (h) { seen.observe(h); });
  }

  /* Copy buttons: only where a block looks like something a reader would run or paste. */
  function addCopy() {
    document.querySelectorAll("pre").forEach(function (pre) {
      if (!navigator.clipboard) return;
      var b = document.createElement("button");
      b.type = "button";
      b.className = "copy";
      b.textContent = T.copy;
      b.addEventListener("click", function () {
        var code = pre.querySelector("code");
        navigator.clipboard.writeText((code || pre).textContent).then(function () {
          b.textContent = T.copied;
          setTimeout(function () { b.textContent = T.copy; }, 1400);
        }).catch(function () { b.textContent = T.copyFail; });
      });
      pre.appendChild(b);
    });
  }

  /* Map lens: hovering or focusing a ring segment previews its page beside the map. */
  function wireLens() {
    var lens = document.getElementById("lens");
    if (!lens) return;
    var rest = lens.innerHTML;
    var segs = document.querySelectorAll(".seg");
    function show(seg) {
      segs.forEach(function (s) { s.classList.toggle("on", s === seg); });
      var chips = (seg.getAttribute("data-chips") || "").split("|").filter(Boolean);
      var href = seg.getAttribute("href");
      lens.style.setProperty("--lc", seg.style.getPropertyValue("--c"));
      lens.textContent = "";
      var ey = document.createElement("div"); ey.className = "ey"; ey.textContent = seg.getAttribute("data-layer");
      var h = document.createElement("h2"); h.textContent = seg.getAttribute("data-title");
      var p = document.createElement("p"); p.textContent = seg.getAttribute("data-desc");
      var c = document.createElement("div"); c.className = "chips";
      chips.forEach(function (t) { var s = document.createElement("span"); s.className = "chip"; s.textContent = t; c.appendChild(s); });
      lens.appendChild(ey); lens.appendChild(h); lens.appendChild(p); lens.appendChild(c);
      if (href) {
        var a = document.createElement("a"); a.className = "go"; a.href = href; a.textContent = T.open;
        lens.appendChild(a);
      } else {
        var w = document.createElement("p"); w.className = "hint"; w.textContent = T.writing;
        lens.appendChild(w);
      }
    }
    segs.forEach(function (seg) {
      seg.addEventListener("mouseenter", function () { show(seg); });
      seg.addEventListener("focus", function () { show(seg); });
    });
    var map = document.querySelector(".map");
    if (map) map.addEventListener("mouseleave", function () {
      if (map.contains(document.activeElement)) return;
      segs.forEach(function (s) { s.classList.remove("on"); });
      lens.style.removeProperty("--lc");
      lens.innerHTML = rest;
    });
  }

  function start() { addThemeSwitch(); keepSection(); buildRail(); addCopy(); wireLens(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
