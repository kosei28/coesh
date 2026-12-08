import { defineConfig } from "@pandacss/dev";

export default defineConfig({
  presets: ["@pandacss/preset-base", "@pandacss/preset-panda"],
  preflight: true,
  jsxFramework: "solid",
  include: ["./src/**/*.{ts,tsx}"],
  exclude: [],
  conditions: {
    extend: {
      open: '&[data-open], &[data-state="open"]',
      pressed: '&[data-pressed], &[aria-pressed="true"]',
      active: '&[data-active="true"]',
    },
  },
  globalCss: {
    "html, body, #root": {
      margin: 0,
      padding: 0,
      width: "100%",
      height: "100%",
      overflow: "hidden",
      background: "transparent",
      fontFamily: "body",
      color: "fg.primary",
      WebkitFontSmoothing: "antialiased",
      userSelect: "none",
    },
    "*, *::before, *::after": {
      boxSizing: "border-box",
    },
  },
  theme: {
    extend: {
      keyframes: {
        pulseDot: {
          "0%, 100%": { opacity: "1", transform: "scale(1)" },
          "50%": { opacity: "0.45", transform: "scale(0.82)" },
        },
        shimmerText: {
          "0%, 100%": { opacity: "0.62" },
          "50%": { opacity: "0.95" },
        },
        hudEnter: {
          "0%": { opacity: "0", transform: "translateY(10px) scale(0.97)" },
          "100%": { opacity: "1", transform: "translateY(0) scale(1)" },
        },
      },
      tokens: {
        fonts: {
          body: {
            value:
              '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Hiragino Sans", "Noto Sans JP", system-ui, sans-serif',
          },
          mono: {
            value:
              '"SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, monospace',
          },
        },
        radii: {
          hud: { value: "20px" },
          card: { value: "12px" },
          pill: { value: "9999px" },
        },
      },
      semanticTokens: {
        colors: {
          surface: {
            hud: { value: "rgba(18, 20, 26, 0.88)" },
            hudBorder: { value: "rgba(255, 255, 255, 0.14)" },
            inset: { value: "rgba(255, 255, 255, 0.06)" },
            insetBorder: { value: "rgba(255, 255, 255, 0.09)" },
          },
          fg: {
            primary: { value: "#F5F7FA" },
            provisional: { value: "rgba(245, 247, 250, 0.58)" },
            muted: { value: "rgba(226, 232, 240, 0.56)" },
            subtle: { value: "rgba(226, 232, 240, 0.38)" },
          },
          accent: {
            dictate: { value: "#38BDF8" },
            dictateSoft: { value: "rgba(56, 189, 248, 0.16)" },
            dictateBorder: { value: "rgba(56, 189, 248, 0.36)" },
            edit: { value: "#C084FC" },
            editSoft: { value: "rgba(192, 132, 252, 0.18)" },
            editBorder: { value: "rgba(192, 132, 252, 0.4)" },
            success: { value: "#34D399" },
            warn: { value: "#FBBF24" },
            error: { value: "#F87171" },
            errorSoft: { value: "rgba(248, 113, 113, 0.16)" },
          },
        },
      },
    },
  },
  outdir: "styled-system",
});
