import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";

// On macOS the window is transparent with system vibrancy behind it
// (tauri.macos.conf.json); elsewhere the CSS draws its own wallpaper.
if ("__TAURI_INTERNALS__" in window && navigator.userAgent.includes("Mac")) {
  document.documentElement.classList.add("native-glass");
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
