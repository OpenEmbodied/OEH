/* OpenEmbodied Harness Atlas: applies the reader's saved colour theme before the page paints.
   Without a saved choice the page follows the system setting. The switch itself is added by atlas.js. */
(function () {
  try {
    var t = localStorage.getItem("oeh-atlas-theme");
    if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
  } catch (e) { /* storage can be unavailable in a sandboxed frame: follow the system setting */ }
})();
