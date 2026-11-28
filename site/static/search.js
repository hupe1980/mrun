// Docs search: loads the Zola elasticlunr index on first use and shows the top matches.
(function () {
  const menu = document.querySelector(".docs-menu");
  if (menu) {
    const narrow = window.matchMedia("(max-width: 860px)");
    const setMenu = () => { menu.open = !narrow.matches; };
    setMenu();
    narrow.addEventListener("change", setMenu);
  }

  const input = document.getElementById("search");
  const list = document.getElementById("search-results");
  if (!input || !list) return;

  const base = document.querySelector('link[rel="icon"]').href.replace(/favicon\.svg.*$/, "");
  let index = null;
  let loading = null;

  function load() {
    loading = loading || fetch(base + "search_index.en.json")
      .then((r) => r.json())
      .then((data) => { index = elasticlunr.Index.load(data); });
    return loading;
  }

  function escape(text) {
    const div = document.createElement("div");
    div.textContent = text || "";
    return div.innerHTML;
  }

  function render(query) {
    if (!query.trim()) { list.hidden = true; list.innerHTML = ""; return; }
    const hits = index.search(query, {
      bool: "AND",
      expand: true,
      fields: { title: { boost: 3 }, description: { boost: 2 }, body: { boost: 1 } },
    }).slice(0, 8);
    list.innerHTML = hits.length
      ? hits.map((h) => {
          const doc = index.documentStore.getDoc(h.ref);
          return `<li><a href="${h.ref}">${escape(doc.title)}<small>${escape(doc.description || doc.body.slice(0, 90))}</small></a></li>`;
        }).join("")
      : '<li class="empty">No results</li>';
    list.hidden = false;
  }

  input.addEventListener("focus", load, { once: true });
  input.addEventListener("input", () => load().then(() => render(input.value)));
  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { input.value = ""; render(""); }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); }
  });
})();
