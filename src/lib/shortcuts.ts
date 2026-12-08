import type { ModifierKey, ShortcutConfig } from "../types/index.ts";

export const DEFAULT_PTT_SHORTCUT: ShortcutConfig = {
  kind: "modifier_only",
  modifier: "right_option",
};

export const DEFAULT_CONFIRM_SHORTCUT: ShortcutConfig = {
  kind: "key_combo",
  keycode: 36,
  modifiers: [],
};

export const DEFAULT_CANCEL_SHORTCUT: ShortcutConfig = {
  kind: "key_combo",
  keycode: 53,
  modifiers: [],
};

const MODIFIER_DISPLAY: Record<ModifierKey, string> = {
  left_option: "左 ⌥ Option",
  right_option: "右 ⌥ Option",
  left_command: "左 ⌘ Command",
  right_command: "右 ⌘ Command",
  left_control: "左 ⌃ Control",
  right_control: "右 ⌃ Control",
  left_shift: "左 ⇧ Shift",
  right_shift: "右 ⇧ Shift",
  fn: "Fn / Globe",
};

const MODIFIER_COMBO_SYMBOL: Record<ModifierKey, string> = {
  left_option: "⌥",
  right_option: "⌥",
  left_command: "⌘",
  right_command: "⌘",
  left_control: "⌃",
  right_control: "⌃",
  left_shift: "⇧",
  right_shift: "⇧",
  fn: "Fn",
};

const KEYCODE_LABELS: Record<number, string> = {
  0: "A",
  1: "S",
  2: "D",
  3: "F",
  4: "H",
  5: "G",
  6: "Z",
  7: "X",
  8: "C",
  9: "V",
  11: "B",
  12: "Q",
  13: "W",
  14: "E",
  15: "R",
  16: "Y",
  17: "T",
  18: "1",
  19: "2",
  20: "3",
  21: "4",
  22: "6",
  23: "5",
  24: "=",
  25: "9",
  26: "7",
  27: "-",
  28: "8",
  29: "0",
  30: "]",
  31: "O",
  32: "U",
  33: "[",
  34: "I",
  35: "P",
  36: "Return",
  37: "L",
  38: "J",
  39: "'",
  40: "K",
  41: ";",
  42: "\\",
  43: ",",
  44: "/",
  45: "N",
  46: "M",
  47: ".",
  48: "Tab",
  49: "Space",
  50: "`",
  51: "Delete",
  53: "Esc",
  65: "Keypad .",
  67: "Keypad *",
  69: "Keypad +",
  71: "Clear",
  75: "Keypad /",
  76: "Enter",
  78: "Keypad -",
  81: "Keypad =",
  82: "Keypad 0",
  83: "Keypad 1",
  84: "Keypad 2",
  85: "Keypad 3",
  86: "Keypad 4",
  87: "Keypad 5",
  88: "Keypad 6",
  89: "Keypad 7",
  91: "Keypad 8",
  92: "Keypad 9",
  93: "¥",
  94: "_",
  96: "F5",
  97: "F6",
  98: "F7",
  99: "F3",
  100: "F8",
  101: "F9",
  102: "英数",
  103: "F11",
  104: "かな",
  105: "F13",
  107: "F14",
  109: "F10",
  111: "F12",
  113: "F15",
  114: "Help",
  115: "Home",
  116: "PageUp",
  117: "FwdDel",
  118: "F4",
  119: "End",
  120: "F2",
  121: "PageDown",
  122: "F1",
  123: "←",
  124: "→",
  125: "↓",
  126: "↑",
};

export function formatShortcut(sc: ShortcutConfig): string {
  if (sc.kind === "modifier_only") {
    return MODIFIER_DISPLAY[sc.modifier] ?? sc.modifier;
  }
  const parts = sc.modifiers.map((m) => MODIFIER_COMBO_SYMBOL[m] ?? m);
  parts.push(KEYCODE_LABELS[sc.keycode] ?? `Key(${sc.keycode})`);
  return parts.join(" + ");
}

export function shortcutsEqual(a: ShortcutConfig, b: ShortcutConfig): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === "modifier_only" && b.kind === "modifier_only") {
    return a.modifier === b.modifier;
  }
  if (a.kind === "key_combo" && b.kind === "key_combo") {
    return (
      a.keycode === b.keycode &&
      a.modifiers.length === b.modifiers.length &&
      a.modifiers.every((m, idx) => m === b.modifiers[idx])
    );
  }
  return false;
}
