import pandacss from "@pandacss/vite";
import solid from "@solidjs/vite-plugin";
import { defineConfig } from "vite";

const env =
  (
    globalThis as {
      process?: { env?: Record<string, string | undefined> };
    }
  ).process?.env ?? {};
const host = env.TAURI_DEV_HOST;
const isDebug = Boolean(env.TAURI_ENV_DEBUG);

export default defineConfig({
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    host: host || false,
    hmr: host
      ? {
          protocol: "ws",
          host,
          port: 1421,
        }
      : undefined,
    watch: {
      ignored: ["**/src-tauri/**", "**/asr-worker/**"],
    },
  },
  envPrefix: ["VITE_", "TAURI_ENV_*"],
  optimizeDeps: {
    exclude: ["@ui-sdk/core"],
  },
  build: {
    target: "safari16",
    minify: !isDebug ? "oxc" : false,
    sourcemap: isDebug,
  },
  plugins: [pandacss(), solid()],
});
