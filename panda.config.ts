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
    "*::-webkit-scrollbar": {
      width: "5px",
    },
    "*::-webkit-scrollbar-track": {
      background: "transparent",
    },
    "*::-webkit-scrollbar-thumb": {
      background: "rgba(255, 255, 255, 0.16)",
      borderRadius: "9999px",
    },
  },
  theme: {
    extend: {
      keyframes: {
        pulseDot: {
          "0%, 100%": { opacity: "1", transform: "scale(1)" },
          "50%": { opacity: "0.42", transform: "scale(0.84)" },
        },
        indeterminateSlide: {
          "0%": { transform: "translateX(-110%)" },
          "100%": { transform: "translateX(260%)" },
        },
        hudEnter: {
          "0%": { opacity: "0" },
          "100%": { opacity: "1" },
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
          hud: { value: "18px" },
          card: { value: "12px" },
          pill: { value: "9999px" },
        },
      },
      semanticTokens: {
        colors: {
          surface: {
            hud: { value: "rgba(16, 18, 24, 0.90)" },
            hudBorder: { value: "rgba(255, 255, 255, 0.13)" },
            panel: { value: "#11141B" },
            inset: { value: "rgba(255, 255, 255, 0.055)" },
            insetBorder: { value: "rgba(255, 255, 255, 0.09)" },
          },
          fg: {
            primary: { value: "#F5F7FA" },
            provisional: { value: "rgba(245, 247, 250, 0.72)" },
            muted: { value: "rgba(226, 232, 240, 0.62)" },
            subtle: { value: "rgba(226, 232, 240, 0.42)" },
          },
          accent: {
            dictate: { value: "#38BDF8" },
            dictateSoft: { value: "rgba(56, 189, 248, 0.14)" },
            dictateBorder: { value: "rgba(56, 189, 248, 0.32)" },
            edit: { value: "#C084FC" },
            editSoft: { value: "rgba(192, 132, 252, 0.14)" },
            editBorder: { value: "rgba(192, 132, 252, 0.34)" },
            success: { value: "#34D399" },
            successSoft: { value: "rgba(52, 211, 153, 0.14)" },
            warn: { value: "#FBBF24" },
            error: { value: "#F87171" },
            errorSoft: { value: "rgba(248, 113, 113, 0.14)" },
          },
        },
      },
    },
  },
  outdir: "styled-system",
});
