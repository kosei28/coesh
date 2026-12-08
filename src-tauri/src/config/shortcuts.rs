use serde::{Deserialize, Serialize};

/// Active runtime shortcuts shared with the macOS global hotkey tap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveShortcuts {
    pub push_to_talk: ShortcutConfig,
    pub confirm: ShortcutConfig,
    pub cancel: ShortcutConfig,
}

impl ActiveShortcuts {
    pub fn from_config(cfg: &super::AppConfig) -> Self {
        Self {
            push_to_talk: cfg.shortcut.clone(),
            confirm: cfg.confirm_shortcut.clone(),
            cancel: cfg.cancel_shortcut.clone(),
        }
    }
}

pub fn default_confirm_shortcut() -> ShortcutConfig {
    ShortcutConfig::KeyCombo {
        keycode: 36, // Return
        modifiers: Vec::new(),
    }
}

pub fn default_cancel_shortcut() -> ShortcutConfig {
    ShortcutConfig::KeyCombo {
        keycode: 53, // Escape
        modifiers: Vec::new(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShortcutConfig {
    ModifierOnly { modifier: ModifierKey },
    KeyCombo {
        /// macOS Carbon/HIToolbox virtual keycode (`kVK_*`).
        keycode: u16,
        modifiers: Vec<ModifierKey>,
    },
}

impl Default for ShortcutConfig {
    fn default() -> Self {
        Self::ModifierOnly {
            modifier: ModifierKey::RightOption,
        }
    }
}

impl ShortcutConfig {
    pub fn display_label(&self) -> String {
        match self {
            Self::ModifierOnly { modifier } => modifier.display_label().to_string(),
            Self::KeyCombo { keycode, modifiers } => {
                let mut parts: Vec<String> = modifiers
                    .iter()
                    .map(|m| m.combo_symbol().to_string())
                    .collect();
                parts.push(keycode_display_name(*keycode));
                parts.join(" + ")
            }
        }
    }
}

pub fn keycode_display_name(keycode: u16) -> String {
    match keycode {
        0 => "A",
        1 => "S",
        2 => "D",
        3 => "F",
        4 => "H",
        5 => "G",
        6 => "Z",
        7 => "X",
        8 => "C",
        9 => "V",
        11 => "B",
        12 => "Q",
        13 => "W",
        14 => "E",
        15 => "R",
        16 => "Y",
        17 => "T",
        18 => "1",
        19 => "2",
        20 => "3",
        21 => "4",
        22 => "6",
        23 => "5",
        24 => "=",
        25 => "9",
        26 => "7",
        27 => "-",
        28 => "8",
        29 => "0",
        30 => "]",
        31 => "O",
        32 => "U",
        33 => "[",
        34 => "I",
        35 => "P",
        36 => "Return",
        37 => "L",
        38 => "J",
        39 => "'",
        40 => "K",
        41 => ";",
        42 => "\\",
        43 => ",",
        44 => "/",
        45 => "N",
        46 => "M",
        47 => ".",
        48 => "Tab",
        49 => "Space",
        50 => "`",
        51 => "Delete",
        53 => "Esc",
        65 => "Keypad .",
        67 => "Keypad *",
        69 => "Keypad +",
        71 => "Clear",
        75 => "Keypad /",
        76 => "Enter",
        78 => "Keypad -",
        81 => "Keypad =",
        82 => "Keypad 0",
        83 => "Keypad 1",
        84 => "Keypad 2",
        85 => "Keypad 3",
        86 => "Keypad 4",
        87 => "Keypad 5",
        88 => "Keypad 6",
        89 => "Keypad 7",
        91 => "Keypad 8",
        92 => "Keypad 9",
        93 => "¥",
        94 => "_",
        96 => "F5",
        97 => "F6",
        98 => "F7",
        99 => "F3",
        100 => "F8",
        101 => "F9",
        102 => "英数",
        103 => "F11",
        104 => "かな",
        105 => "F13",
        107 => "F14",
        109 => "F10",
        111 => "F12",
        113 => "F15",
        114 => "Help",
        115 => "Home",
        116 => "PageUp",
        117 => "FwdDel",
        118 => "F4",
        119 => "End",
        120 => "F2",
        121 => "PageDown",
        122 => "F1",
        123 => "←",
        124 => "→",
        125 => "↓",
        126 => "↑",
        other => return format!("Key({other})"),
    }
    .to_string()
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ModifierKey {
    LeftOption,
    RightOption,
    LeftCommand,
    RightCommand,
    LeftControl,
    RightControl,
    LeftShift,
    RightShift,
    Fn,
}

impl ModifierKey {
    pub const ALL: [Self; 9] = [
        Self::LeftOption,
        Self::RightOption,
        Self::LeftCommand,
        Self::RightCommand,
        Self::LeftControl,
        Self::RightControl,
        Self::LeftShift,
        Self::RightShift,
        Self::Fn,
    ];

    pub const fn keycode(self) -> u16 {
        match self {
            Self::LeftCommand => 55,
            Self::RightCommand => 54,
            Self::LeftShift => 56,
            Self::RightShift => 60,
            Self::LeftOption => 58,
            Self::RightOption => 61,
            Self::LeftControl => 59,
            Self::RightControl => 62,
            Self::Fn => 63,
        }
    }

    /// Device-dependent `CGEventFlags` bitmask (`NX_DEVICE*KEYMASK` from `IOLLEvent.h`).
    pub const fn device_flag_mask(self) -> u64 {
        match self {
            Self::LeftControl => 0x0000_0001,
            Self::LeftShift => 0x0000_0002,
            Self::RightShift => 0x0000_0004,
            Self::LeftCommand => 0x0000_0008,
            Self::RightCommand => 0x0000_0010,
            Self::LeftOption => 0x0000_0020,
            Self::RightOption => 0x0000_0040,
            Self::RightControl => 0x0000_2000,
            Self::Fn => 0x0080_0000,
        }
    }

    /// Side-agnostic `CGEventFlags` bitmask.
    pub const fn generic_flag_mask(self) -> u64 {
        match self {
            Self::LeftOption | Self::RightOption => 0x0008_0000,
            Self::LeftCommand | Self::RightCommand => 0x0010_0000,
            Self::LeftControl | Self::RightControl => 0x0004_0000,
            Self::LeftShift | Self::RightShift => 0x0002_0000,
            Self::Fn => 0x0080_0000,
        }
    }

    pub const fn display_label(self) -> &'static str {
        match self {
            Self::LeftOption => "Left ⌥ Option",
            Self::RightOption => "Right ⌥ Option",
            Self::LeftCommand => "Left ⌘ Command",
            Self::RightCommand => "Right ⌘ Command",
            Self::LeftControl => "Left ⌃ Control",
            Self::RightControl => "Right ⌃ Control",
            Self::LeftShift => "Left ⇧ Shift",
            Self::RightShift => "Right ⇧ Shift",
            Self::Fn => "Fn / Globe",
        }
    }

    pub const fn combo_symbol(self) -> &'static str {
        match self {
            Self::LeftOption | Self::RightOption => "⌥",
            Self::LeftCommand | Self::RightCommand => "⌘",
            Self::LeftControl | Self::RightControl => "⌃",
            Self::LeftShift | Self::RightShift => "⇧",
            Self::Fn => "Fn",
        }
    }

    pub const fn from_keycode(keycode: u16) -> Option<Self> {
        match keycode {
            55 => Some(Self::LeftCommand),
            54 => Some(Self::RightCommand),
            56 => Some(Self::LeftShift),
            60 => Some(Self::RightShift),
            58 => Some(Self::LeftOption),
            61 => Some(Self::RightOption),
            59 => Some(Self::LeftControl),
            62 => Some(Self::RightControl),
            63 => Some(Self::Fn),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_keycode_bijection_holds_for_all_variants() {
        for m in ModifierKey::ALL {
            assert_eq!(ModifierKey::from_keycode(m.keycode()), Some(m));
        }
        assert_eq!(ModifierKey::from_keycode(999), None);
    }

    #[test]
    fn shortcut_json_roundtrip_and_display_labels() {
        let ptt = ShortcutConfig::default();
        let json = serde_json::to_string(&ptt).expect("serialize");
        let parsed: ShortcutConfig = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, ptt);
        assert_eq!(ptt.display_label(), "Right ⌥ Option");

        let combo = ShortcutConfig::KeyCombo {
            keycode: 36,
            modifiers: vec![ModifierKey::LeftCommand, ModifierKey::LeftShift],
        };
        let combo_json = serde_json::to_string(&combo).expect("serialize combo");
        let combo_parsed: ShortcutConfig =
            serde_json::from_str(&combo_json).expect("deserialize combo");
        assert_eq!(combo_parsed, combo);
        assert_eq!(combo.display_label(), "⌘ + ⇧ + Return");

        let unknown = ShortcutConfig::KeyCombo {
            keycode: 255,
            modifiers: vec![],
        };
        assert_eq!(unknown.display_label(), "Key(255)");
    }
}
