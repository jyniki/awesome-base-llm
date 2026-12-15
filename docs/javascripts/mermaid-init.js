(function () {
  function mermaidTheme() {
    return document.body.getAttribute("data-md-color-scheme") === "slate"
      ? "dark"
      : "default";
  }

  function promotePreToDiv() {
    document.querySelectorAll("pre.mermaid").forEach(function (pre) {
      var source = (pre.getAttribute("data-mermaid-source") || pre.textContent).trim();
      var div = document.createElement("div");
      div.className = "mermaid";
      if (source) {
        div.setAttribute("data-mermaid-source", source);
        div.textContent = source;
      }
      pre.replaceWith(div);
    });
  }

  function restoreIfNeeded() {
    document.querySelectorAll("div.mermaid").forEach(function (el) {
      var source = el.getAttribute("data-mermaid-source");
      if (!source) return;
      if (el.getAttribute("data-processed") || el.querySelector("svg")) {
        el.removeAttribute("data-processed");
        el.textContent = source;
      }
    });
  }

  var lastTheme = null;

  function renderMermaid() {
    if (typeof mermaid === "undefined") return;
    promotePreToDiv();
    var theme = mermaidTheme();
    if (lastTheme && lastTheme !== theme) restoreIfNeeded();
    mermaid.initialize({ startOnLoad: false, theme: theme });
    lastTheme = theme;
    mermaid.run({ querySelector: ".mermaid" });
  }

  promotePreToDiv();

  if (typeof document$ !== "undefined") {
    document$.subscribe(function () {
      lastTheme = null;
      renderMermaid();
    });
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", renderMermaid);
  } else {
    renderMermaid();
  }

  var timer = null;
  new MutationObserver(function () {
    clearTimeout(timer);
    timer = setTimeout(renderMermaid, 50);
  }).observe(document.body, {
    attributes: true,
    attributeFilter: ["data-md-color-scheme"],
  });
})();
