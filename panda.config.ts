import { defineConfig } from "@pandacss/dev";

export default defineConfig({
  presets: ["@pandacss/preset-base", "@pandacss/preset-panda"],
  preflight: true,
  include: ["./src/**/*.{ts,tsx}"],
  exclude: [],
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
            canvas: { value: "#161922" },
            sidebar: { value: "#11141B" },
            card: { value: "rgba(255, 255, 255, 0.038)" },
            cardBorder: { value: "rgba(255, 255, 255, 0.068)" },
            subtleHover: { value: "rgba(255, 255, 255, 0.06)" },
            control: { value: "rgba(255, 255, 255, 0.08)" },
            controlHover: { value: "rgba(255, 255, 255, 0.13)" },
            trackIdle: { value: "rgba(255, 255, 255, 0.24)" },
            divider: { value: "rgba(255, 255, 255, 0.06)" },
            field: { value: "rgba(0, 0, 0, 0.24)" },
            popover: { value: "#212634" },
            toast: { value: "#252B3B" },
            backdrop: { value: "rgba(7, 9, 14, 0.64)" },
          },
          fg: {
            primary: { value: "#F5F7FA" },
            onPrimary: { value: "#0F1218" },
            provisional: { value: "rgba(245, 247, 250, 0.54)" },
            muted: { value: "rgba(226, 232, 240, 0.62)" },
            subtle: { value: "rgba(226, 232, 240, 0.42)" },
          },
          accent: {
            primary: { value: "#4A74C9" },
            primarySoft: { value: "rgba(74, 116, 201, 0.20)" },
            primaryText: { value: "#93B4F5" },
            dictate: { value: "#38BDF8" },
            edit: { value: "#C084FC" },
            success: { value: "#34D399" },
            successSoft: { value: "rgba(52, 211, 153, 0.12)" },
            successText: { value: "#6EE7B7" },
            warn: { value: "#FBBF24" },
            warnSoft: { value: "rgba(251, 191, 36, 0.14)" },
            warnText: { value: "#FCD34D" },
            error: { value: "#F87171" },
            errorSoft: { value: "rgba(248, 113, 113, 0.14)" },
            errorHover: { value: "rgba(248, 113, 113, 0.25)" },
            errorText: { value: "#FCA5A5" },
          },
        },
      },
    },
  },
  outdir: "styled-system",
});
