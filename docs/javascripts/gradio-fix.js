// Instant navigation replaces the head, but Gradio caches its CSS imports.
// Keep its styles outside both the head and the replaced page container.
const styles = document.createElement("div");
styles.id = "gradio-styles";
document.body.append(styles);

const urls = new Set();
const preserve = (element) => {
  if (!(element instanceof HTMLLinkElement) || element.rel !== "stylesheet") {
    return;
  }

  const url = new URL(element.href);
  const isGradioCss = url.hostname === "gradio.s3-us-west-2.amazonaws.com"
    && url.pathname.endsWith(".css");
  const isThemeCss = url.hostname === "istupakov-onnx-asr.hf.space"
    && url.pathname === "/theme.css";
  if (!isGradioCss && !isThemeCss) {
    return;
  }

  if (urls.has(url.href)) {
    element.remove();
    return;
  }
  urls.add(url.href);
  styles.append(element);
};

new MutationObserver((mutations) => {
  for (const mutation of mutations) {
    mutation.addedNodes.forEach(preserve);
  }
}).observe(document.head, { childList: true });

document.head.querySelectorAll('link[rel="stylesheet"]').forEach(preserve);

const syncTheme = () => {
  const dark = document.body.dataset.mdColorScheme === "slate";
  const mode = dark ? "dark" : "light";
  for (const app of document.querySelectorAll("gradio-app")) {
    if (app.getAttribute("theme_mode") !== mode) {
      app.setAttribute("theme_mode", mode);
    }
    if (app.classList.contains("dark") !== dark) {
      app.classList.toggle("dark", dark);
    }
  }
};

// Gradio can change its class when the system theme changes. The site's
// resolved palette takes precedence, including an explicit user selection.
const themeObserver = new MutationObserver(syncTheme);
const watchTheme = () => {
  themeObserver.disconnect();
  themeObserver.observe(document.body, {
    attributes: true,
    attributeFilter: ["data-md-color-scheme"],
  });
  for (const app of document.querySelectorAll("gradio-app")) {
    themeObserver.observe(app, { attributes: true, attributeFilter: ["class"] });
  }
  syncTheme();
};

watchTheme();
document$.subscribe(watchTheme);
