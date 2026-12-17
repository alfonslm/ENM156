// The page's colours, from the CSS variables in style.css, and the light/dark
// switch. The system's setting holds until the switch is used; the choice is
// then saved in localStorage, if the browser allows site data. data-theme is
// set first by the script at the top of index.html.

export const theme = new EventTarget(); // "change" when the colours change

const colours = new Map(); // read once per theme: the charts redraw at every block
theme.addEventListener("change", () => colours.clear());

export function colour(name) {
  if (!colours.has(name)) {
    colours.set(name, getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim());
  }
  return colours.get(name);
}

// A "#rrggbb" variable as [r, g, b].
export function rgb(name) {
  const hex = colour(name).slice(1);
  return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

const system = matchMedia("(prefers-color-scheme: dark)");
const root = document.documentElement;

function saved() {
  try {
    return localStorage.getItem("theme");
  } catch {
    return null; // site data blocked
  }
}

const mode = () => root.dataset.theme;

export function setupThemeSwitch() {
  const button = document.getElementById("theme-switch");
  const changed = () => {
    button.textContent = mode() === "dark" ? "Light mode" : "Dark mode";
    theme.dispatchEvent(new Event("change"));
  };
  button.addEventListener("click", () => {
    root.dataset.theme = mode() === "dark" ? "light" : "dark";
    try {
      localStorage.setItem("theme", root.dataset.theme);
    } catch {} // not remembered, but the page works
    changed();
  });
  system.addEventListener("change", () => {
    if (saved()) return; // the switch's choice holds
    root.dataset.theme = system.matches ? "dark" : "light";
    changed();
  });
  changed();
}
