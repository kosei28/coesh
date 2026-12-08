import { invoke } from "@tauri-apps/api/core";
import { createSignal, onSettled } from "solid-js";
import { SettingsWindow } from "./components/SettingsWindow.tsx";
import { VoiceHud } from "./components/VoiceHud.tsx";
import {
  fetchInitialHudState,
  isTauriRuntime,
  subscribeHudState,
} from "./lib/tauri.ts";
import { INITIAL_HUD_STATE, type HudState } from "./types/hud.ts";

function logToHost(message: string) {
  if (isTauriRuntime()) {
    void invoke("log_frontend", { message });
  }
}

function OverlayView() {
  const [hud, setHud] = createSignal<HudState>(INITIAL_HUD_STATE);

  onSettled(() => {
    let active = true;
    let unlisten: (() => void) | undefined;

    const onError = (e: ErrorEvent) =>
      logToHost(`window.error: ${e.message} (${e.filename}:${e.lineno})`);
    const onRejection = (e: PromiseRejectionEvent) =>
      logToHost(`unhandledrejection: ${String(e.reason)}`);
    window.addEventListener("error", onError);
    window.addEventListener("unhandledrejection", onRejection);

    void fetchInitialHudState()
      .then((initial) => {
        if (active) setHud(initial);
      })
      .catch((err) => logToHost(`fetchInitialHudState failed: ${String(err)}`));

    void subscribeHudState((next) => {
      if (active) setHud(next);
    })
      .then((fn) => {
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
      })
      .catch((err) => logToHost(`subscribeHudState failed: ${String(err)}`));

    return () => {
      active = false;
      window.removeEventListener("error", onError);
      window.removeEventListener("unhandledrejection", onRejection);
      unlisten?.();
    };
  });

  return <VoiceHud state={hud()} />;
}

export function App() {
  const view =
    typeof window !== "undefined"
      ? new URLSearchParams(window.location.search).get("view")
      : null;

  return view === "settings" || view === "setup" ? (
    <SettingsWindow />
  ) : (
    <OverlayView />
  );
}
