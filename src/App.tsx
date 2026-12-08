import { createStore, onSettled, reconcile } from "solid-js";
import { SettingsWindow } from "./components/SettingsWindow.tsx";
import { VoiceHud } from "./components/VoiceHud.tsx";
import {
  fetchInitialHudState,
  logFrontend,
  subscribeHudState,
} from "./lib/tauri.ts";
import { INITIAL_HUD_STATE, type HudState } from "./types/index.ts";

function OverlayView() {
  const [hud, setHud] = createStore<HudState>(
    structuredClone(INITIAL_HUD_STATE),
  );

  onSettled(() => {
    let active = true;
    let unlisten: (() => void) | undefined;

    const onError = (e: ErrorEvent) =>
      logFrontend(`window.error: ${e.message} (${e.filename}:${e.lineno})`);
    const onRejection = (e: PromiseRejectionEvent) =>
      logFrontend(`unhandledrejection: ${String(e.reason)}`);
    window.addEventListener("error", onError);
    window.addEventListener("unhandledrejection", onRejection);

    void fetchInitialHudState()
      .then((initial) => {
        if (active) setHud(reconcile(initial));
      })
      .catch((err) =>
        logFrontend(`fetchInitialHudState failed: ${String(err)}`),
      );

    void subscribeHudState((next) => {
      if (active) setHud(reconcile(next));
    })
      .then((fn) => {
        if (active) unlisten = fn;
        else fn();
      })
      .catch((err) => logFrontend(`subscribeHudState failed: ${String(err)}`));

    return () => {
      active = false;
      window.removeEventListener("error", onError);
      window.removeEventListener("unhandledrejection", onRejection);
      unlisten?.();
    };
  });

  return <VoiceHud state={hud} />;
}

export function App() {
  const view =
    typeof window !== "undefined"
      ? new URLSearchParams(window.location.search).get("view")
      : null;

  return view === "settings" ? <SettingsWindow /> : <OverlayView />;
}
