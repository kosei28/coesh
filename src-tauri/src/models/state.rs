use crate::config::{models_base_dir, AsrConfig, LlmConfig};
use crate::models::catalog::{
    asr_model_spec, llm_model_spec, needs_embedded_llm, resolved_asr_repo, uses_embedded_asr,
    ModelKind, ASR_MODEL_SPECS, LLM_MODEL_SPECS,
};
use crate::models::storage::{
    asr_spec_disk_bytes_in, is_asr_spec_ready_in, is_llm_spec_ready_in, llm_spec_disk_bytes_in,
};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelItemStatus {
    #[default]
    NotDownloaded,
    Downloading,
    Ready,
    Error,
}

#[derive(Debug, Clone, Default)]
pub struct ModelDownloadProgress {
    pub status: ModelItemStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ModelRuntimeInfo {
    pub download: Option<ModelDownloadProgress>,
    pub error_message: Option<String>,
    pub is_loading: bool,
    pub is_loaded: bool,
}

impl ModelRuntimeInfo {
    pub fn clear_download(&mut self) {
        self.download = None;
        self.error_message = None;
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCatalogItem {
    pub id: String,
    pub kind: ModelKind,
    pub model_key: String,
    pub name: String,
    pub spec_label: String,
    pub description: String,
    pub repo: String,
    pub status: ModelItemStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub error_message: Option<String>,
    pub is_active: bool,
    pub is_loading: bool,
    pub is_loaded: bool,
    pub can_delete: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupState {
    pub needs_download: bool,
    pub has_active_downloads: bool,
    pub models: Vec<ModelCatalogItem>,
    pub total_disk_bytes: u64,
    pub models_dir: String,
}

struct ItemMeta<'a> {
    id: &'a str,
    kind: ModelKind,
    model_key: &'a str,
    name: &'a str,
    spec_label: &'a str,
    description: &'a str,
    repo: &'a str,
    is_active: bool,
    disk_ready: bool,
    disk_done: u64,
    disk_total: u64,
}

fn project_catalog_item(meta: ItemMeta<'_>, rt: Option<&ModelRuntimeInfo>) -> ModelCatalogItem {
    let (status, downloaded_bytes, total_bytes, speed_bps, error_message) =
        if let Some(dl) = rt.and_then(|r| r.download.as_ref()) {
            (
                dl.status,
                dl.downloaded_bytes,
                dl.total_bytes.max(dl.downloaded_bytes),
                dl.speed_bps,
                None,
            )
        } else if meta.disk_ready {
            (ModelItemStatus::Ready, meta.disk_done, meta.disk_total, 0, None)
        } else if let Some(err) = rt.and_then(|r| r.error_message.clone()) {
            (ModelItemStatus::Error, meta.disk_done, meta.disk_total, 0, Some(err))
        } else {
            (
                ModelItemStatus::NotDownloaded,
                meta.disk_done,
                meta.disk_total,
                0,
                None,
            )
        };

    let is_downloading = status == ModelItemStatus::Downloading;
    let is_loading = meta.is_active && rt.map(|r| r.is_loading).unwrap_or(false);
    let is_loaded = meta.is_active && meta.disk_ready && rt.map(|r| r.is_loaded).unwrap_or(false);
    let can_delete = !meta.is_active && !is_downloading && (meta.disk_ready || meta.disk_done > 0);

    ModelCatalogItem {
        id: meta.id.to_string(),
        kind: meta.kind,
        model_key: meta.model_key.to_string(),
        name: meta.name.to_string(),
        spec_label: meta.spec_label.to_string(),
        description: meta.description.to_string(),
        repo: meta.repo.to_string(),
        status,
        downloaded_bytes,
        total_bytes,
        speed_bps,
        error_message,
        is_active: meta.is_active,
        is_loading,
        is_loaded,
        can_delete,
    }
}

pub fn build_setup_state(
    asr_cfg: &AsrConfig,
    llm_cfg: &LlmConfig,
    runtime: &HashMap<String, ModelRuntimeInfo>,
) -> SetupState {
    build_setup_state_in(&models_base_dir(), asr_cfg, llm_cfg, runtime)
}

pub(crate) fn build_setup_state_in(
    base_dir: &Path,
    asr_cfg: &AsrConfig,
    llm_cfg: &LlmConfig,
    runtime: &HashMap<String, ModelRuntimeInfo>,
) -> SetupState {
    let mut models = Vec::new();
    let mut total_disk_bytes = 0u64;

    let active_asr = asr_model_spec(asr_cfg);
    let embedded_asr = uses_embedded_asr(asr_cfg);
    for &spec in ASR_MODEL_SPECS {
        let is_active = embedded_asr && spec.id == active_asr.id;
        let disk_ready = is_asr_spec_ready_in(base_dir, spec, asr_cfg);
        let (disk_done, disk_total) = asr_spec_disk_bytes_in(base_dir, spec, asr_cfg, disk_ready);
        total_disk_bytes = total_disk_bytes.saturating_add(disk_done);

        models.push(project_catalog_item(
            ItemMeta {
                id: spec.id,
                kind: ModelKind::Asr,
                model_key: spec.model_key,
                name: spec.display_name,
                spec_label: spec.spec_label,
                description: spec.description,
                repo: resolved_asr_repo(spec, asr_cfg),
                is_active,
                disk_ready,
                disk_done,
                disk_total,
            },
            runtime.get(spec.id),
        ));
    }

    let active_llm = llm_model_spec(llm_cfg);
    let embedded_llm_needed = needs_embedded_llm(llm_cfg);
    for &spec in LLM_MODEL_SPECS {
        let is_active = embedded_llm_needed && spec.id == active_llm.id;
        let disk_ready = is_llm_spec_ready_in(base_dir, spec, llm_cfg);
        let (disk_done, disk_total) = llm_spec_disk_bytes_in(base_dir, spec, llm_cfg, disk_ready);
        total_disk_bytes = total_disk_bytes.saturating_add(disk_done);

        models.push(project_catalog_item(
            ItemMeta {
                id: spec.id,
                kind: ModelKind::Llm,
                model_key: spec.model_key,
                name: spec.display_name,
                spec_label: spec.spec_label,
                description: spec.description,
                repo: spec.repo,
                is_active,
                disk_ready,
                disk_done,
                disk_total,
            },
            runtime.get(spec.id),
        ));
    }

    let needs_download = models
        .iter()
        .any(|m| m.is_active && m.status != ModelItemStatus::Ready);
    let has_active_downloads = models
        .iter()
        .any(|m| m.status == ModelItemStatus::Downloading);

    SetupState {
        needs_download,
        has_active_downloads,
        models,
        total_disk_bytes,
        models_dir: base_dir.to_string_lossy().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::catalog::{
        COHERE_FULL_SPEC, COHERE_NANO_SPEC, GEMMA_4_E4B_SPEC, OFFICIAL_COHERE_WEIGHTS_FILE,
    };
    use crate::models::storage::{asr_spec_dir_in, llm_spec_path_in, part_path};
    use std::fs::{self, File};

    fn write_sparse(path: &Path, len: u64) {
        let f = File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    fn fresh_temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "coesh_test_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn build_setup_state_projects_disk_states_and_can_delete() {
        let root = fresh_temp_dir("models_state");
        let asr_cfg = AsrConfig::default();
        let llm_cfg = LlmConfig::default();

        // 1. Fresh empty dir -> needs_download == true, nothing deletable.
        let st_empty = build_setup_state_in(&root, &asr_cfg, &llm_cfg, &HashMap::new());
        assert!(st_empty.needs_download);
        assert!(!st_empty.has_active_downloads);
        assert_eq!(st_empty.total_disk_bytes, 0);
        assert!(st_empty.models.iter().all(|m| !m.can_delete));

        // 2. Populate active Nano ASR + active Gemma 4 LLM (sparse >= 100 MiB) + partial inactive 2B ASR.
        let nano_dir = asr_spec_dir_in(&root, COHERE_NANO_SPEC, &asr_cfg);
        fs::create_dir_all(&nano_dir).unwrap();
        fs::write(nano_dir.join("config.json"), b"{}").unwrap();
        fs::write(nano_dir.join("tokenizer.json"), b"{}").unwrap();
        write_sparse(&nano_dir.join(OFFICIAL_COHERE_WEIGHTS_FILE), 101 * 1024 * 1024);

        let llm_path = llm_spec_path_in(&root, GEMMA_4_E4B_SPEC, &llm_cfg);
        fs::create_dir_all(llm_path.parent().unwrap()).unwrap();
        write_sparse(&llm_path, 101 * 1024 * 1024);

        let b2_dir = asr_spec_dir_in(&root, COHERE_FULL_SPEC, &asr_cfg);
        fs::create_dir_all(&b2_dir).unwrap();
        fs::write(part_path(&b2_dir.join(OFFICIAL_COHERE_WEIGHTS_FILE)), vec![1u8; 1024]).unwrap();

        let mut rt = HashMap::new();
        rt.insert(
            COHERE_FULL_SPEC.id.to_string(),
            ModelRuntimeInfo {
                error_message: Some("network error".to_string()),
                ..ModelRuntimeInfo::default()
            },
        );

        let st = build_setup_state_in(&root, &asr_cfg, &llm_cfg, &rt);
        assert!(!st.needs_download);

        let nano = st.models.iter().find(|m| m.id == COHERE_NANO_SPEC.id).unwrap();
        assert_eq!(nano.status, ModelItemStatus::Ready);
        assert!(nano.is_active);
        assert!(!nano.can_delete);

        let b2 = st.models.iter().find(|m| m.id == COHERE_FULL_SPEC.id).unwrap();
        assert_eq!(b2.status, ModelItemStatus::Error);
        assert_eq!(b2.downloaded_bytes, 1024);
        assert!(b2.can_delete);

        // Active download disables deletion and reports progress.
        let mut rt_dl = HashMap::new();
        rt_dl.insert(
            COHERE_FULL_SPEC.id.to_string(),
            ModelRuntimeInfo {
                download: Some(ModelDownloadProgress {
                    status: ModelItemStatus::Downloading,
                    downloaded_bytes: 2048,
                    total_bytes: 8192,
                    speed_bps: 512,
                }),
                ..ModelRuntimeInfo::default()
            },
        );
        let st_dl = build_setup_state_in(&root, &asr_cfg, &llm_cfg, &rt_dl);
        assert!(st_dl.has_active_downloads);
        let b2_dl = st_dl.models.iter().find(|m| m.id == COHERE_FULL_SPEC.id).unwrap();
        assert_eq!(b2_dl.status, ModelItemStatus::Downloading);
        assert_eq!(b2_dl.speed_bps, 512);
        assert!(!b2_dl.can_delete);

        // 3. Disabling both AI features marks local LLM inactive, deletable, and not required for download.
        let ai_off = LlmConfig {
            polish_dictation: false,
            edit_enabled: false,
            ..llm_cfg.clone()
        };
        let st_ai_off = build_setup_state_in(&root, &asr_cfg, &ai_off, &HashMap::new());
        assert!(!st_ai_off.needs_download);
        let gemma_off = st_ai_off
            .models
            .iter()
            .find(|m| m.id == GEMMA_4_E4B_SPEC.id)
            .unwrap();
        assert!(!gemma_off.is_active);
        assert!(gemma_off.can_delete);

        // 4. Mixed mode: polish on external API while edit still uses embedded LLM -> local LLM remains active.
        let mixed_llm = LlmConfig {
            polish_model: Some(crate::config::LlmModelBinding {
                provider: "openai_compatible".to_string(),
                model: "gpt-4o-mini".to_string(),
                endpoint: "https://api.openai.com".to_string(),
                api_key: None,
                external_model_id: Some("ext-1".to_string()),
            }),
            ..llm_cfg.clone()
        };
        let st_mixed = build_setup_state_in(&root, &asr_cfg, &mixed_llm, &HashMap::new());
        let gemma_mixed = st_mixed
            .models
            .iter()
            .find(|m| m.id == GEMMA_4_E4B_SPEC.id)
            .unwrap();
        assert!(gemma_mixed.is_active);
        assert!(!gemma_mixed.can_delete);

        // 5. External providers never require local model downloads, while still reporting local disk bytes.
        let ext_asr = AsrConfig {
            provider: "openai_compatible".to_string(),
            endpoint: "https://api.openai.com".to_string(),
            model: "whisper-1".to_string(),
            ..asr_cfg
        };
        let ext_llm = LlmConfig {
            provider: "openai_compatible".to_string(),
            endpoint: "https://api.openai.com".to_string(),
            model: "gpt-4o-mini".to_string(),
            ..llm_cfg
        };
        let st_ext = build_setup_state_in(&root, &ext_asr, &ext_llm, &HashMap::new());
        assert!(!st_ext.needs_download);
        assert!(st_ext.total_disk_bytes > 0);
        assert!(st_ext.models.iter().all(|m| !m.is_active));

        // 5. External providers require non-empty endpoint and model to be considered ready.
        assert!(crate::models::is_asr_model_ready(&ext_asr));
        assert!(crate::models::is_llm_model_ready(&ext_llm));
        assert!(!crate::models::is_llm_model_ready(&LlmConfig {
            provider: "openai_compatible".to_string(),
            endpoint: String::new(),
            model: "gpt-4o-mini".to_string(),
            ..LlmConfig::default()
        }));
        assert!(!crate::models::is_asr_model_ready(&AsrConfig {
            provider: "openai_compatible".to_string(),
            endpoint: "https://api.openai.com".to_string(),
            model: String::new(),
            ..AsrConfig::default()
        }));

        let _ = fs::remove_dir_all(&root);
    }
}
