use super::AppOrchestrator;
use crate::config::AppConfig;
use crate::models::{
    asr_model_spec, delete_catalog_model_files, download_catalog_model, find_asr_spec_by_id,
    find_llm_spec_by_id, is_asr_model_ready, is_asr_spec_ready, is_catalog_model_ready,
    is_llm_spec_ready, llm_model_spec, needs_embedded_llm, uses_embedded_asr, uses_embedded_llm,
    DownloadOutcome, ModelDownloadProgress, ModelItemStatus, SetupState, ASR_MODEL_SPECS,
    LLM_MODEL_SPECS,
};
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::{error, info, warn};

impl AppOrchestrator {
    /// Download all missing active embedded models (first-launch onboarding helper).
    pub fn start_model_download(self: &Arc<Self>) -> Result<SetupState, String> {
        let cfg = self.config.read().clone();
        let mut to_download = Vec::new();
        if uses_embedded_asr(&cfg.asr) && !is_asr_model_ready(&cfg.asr) {
            to_download.push(asr_model_spec(&cfg.asr).id.to_string());
        }
        let llm_spec = llm_model_spec(&cfg.llm);
        if needs_embedded_llm(&cfg.llm) && !is_llm_spec_ready(llm_spec, &cfg.llm) {
            to_download.push(llm_spec.id.to_string());
        }
        for id in to_download {
            let _ = self.download_model(id)?;
        }
        Ok(self.current_setup_state())
    }

    /// Start or resume downloading an individual catalog model without disrupting the active runtime.
    pub fn download_model(self: &Arc<Self>, model_id: String) -> Result<SetupState, String> {
        let is_known =
            find_asr_spec_by_id(&model_id).is_some() || find_llm_spec_by_id(&model_id).is_some();
        if !is_known {
            return Err(format!("不明なモデル ID です: {model_id}"));
        }

        let cfg = self.config.read().clone();
        if is_catalog_model_ready(&model_id, &cfg.asr, &cfg.llm) {
            self.clear_model_download_state(&model_id);
            self.emit_setup();
            return Ok(self.current_setup_state());
        }

        let cancel = {
            let mut active = self.model_downloads.lock();
            if active.contains_key(&model_id) {
                return Ok(self.current_setup_state());
            }
            let token = Arc::new(AtomicBool::new(false));
            active.insert(model_id.clone(), Arc::clone(&token));
            token
        };

        let initial_state = self.current_setup_state();
        let (init_done, init_total) = initial_state
            .models
            .iter()
            .find(|m| m.id == model_id)
            .map(|m| (m.downloaded_bytes, m.total_bytes))
            .unwrap_or((0, 0));

        {
            let mut rt = self.model_runtime.lock();
            let entry = rt.entry(model_id.clone()).or_default();
            entry.error_message = None;
            entry.download = Some(ModelDownloadProgress {
                status: ModelItemStatus::Downloading,
                downloaded_bytes: init_done,
                total_bytes: init_total,
                speed_bps: 0,
            });
        }
        self.emit_setup();

        let orch = Arc::clone(self);
        let id_task = model_id.clone();
        tauri::async_runtime::spawn(async move {
            let client_res = reqwest::Client::builder()
                .user_agent("coesh/0.1 (macOS)")
                .build();

            let outcome = match client_res {
                Ok(client) => {
                    let orch_p = Arc::clone(&orch);
                    let id_p = id_task.clone();
                    let cancel_p = Arc::clone(&cancel);
                    download_catalog_model(
                        &client,
                        &id_task,
                        &cfg.asr,
                        &cfg.llm,
                        &cancel,
                        move |status, done, total, speed| {
                            if cancel_p.load(Ordering::Acquire) {
                                return;
                            }
                            orch_p.update_model_progress(&id_p, status, done, total, speed);
                        },
                    )
                    .await
                }
                Err(err) => Err(err.into()),
            };

            // Only remove our own token so a quick cancel+restart cannot drop the newer token.
            {
                let mut active = orch.model_downloads.lock();
                if active
                    .get(&id_task)
                    .map(|existing| Arc::ptr_eq(existing, &cancel))
                    .unwrap_or(false)
                {
                    active.remove(&id_task);
                }
            }

            let was_cancelled = cancel.load(Ordering::Acquire);
            match outcome {
                Ok(DownloadOutcome::Completed) => {
                    orch.clear_model_download_state(&id_task);
                    orch.emit_setup();

                    let current_cfg = orch.config.read().clone();
                    if uses_embedded_asr(&current_cfg.asr)
                        && asr_model_spec(&current_cfg.asr).id == id_task
                    {
                        orch.preload_active_asr().await;
                    } else if needs_embedded_llm(&current_cfg.llm)
                        && llm_model_spec(&current_cfg.llm).id == id_task
                    {
                        orch.preload_active_llm().await;
                    } else {
                        let _ = orch.system_status().await;
                    }
                }
                Ok(DownloadOutcome::Cancelled) => {
                    orch.clear_model_download_state(&id_task);
                    orch.emit_setup();
                }
                Err(err) => {
                    if was_cancelled {
                        orch.clear_model_download_state(&id_task);
                    } else {
                        error!(model_id = %id_task, "Model download failed: {err:#}");
                        let mut rt = orch.model_runtime.lock();
                        let entry = rt.entry(id_task.clone()).or_default();
                        entry.download = None;
                        entry.error_message = Some(format!("{err:#}"));
                    }
                    orch.emit_setup();
                }
            }
        });

        Ok(self.current_setup_state())
    }

    /// Cancel an in-progress download while preserving its `.part` file for resume.
    pub fn cancel_model_download(&self, model_id: &str) -> Result<SetupState, String> {
        if let Some(cancel) = self.model_downloads.lock().remove(model_id) {
            cancel.store(true, Ordering::Release);
            info!(model_id, "Cancelling model download");
        }
        self.clear_model_download_state(model_id);
        self.emit_setup();
        Ok(self.current_setup_state())
    }

    /// Delete local files for a non-active, non-downloading catalog model.
    pub async fn delete_model(&self, model_id: String) -> Result<SetupState, String> {
        if self.model_downloads.lock().contains_key(&model_id) {
            return Err("ダウンロード中のモデルは削除できません。先にキャンセルしてください。".to_string());
        }
        let cfg = self.config.read().clone();
        let is_active_asr =
            uses_embedded_asr(&cfg.asr) && asr_model_spec(&cfg.asr).id == model_id;
        let is_active_llm =
            needs_embedded_llm(&cfg.llm) && llm_model_spec(&cfg.llm).id == model_id;
        if is_active_asr || is_active_llm {
            return Err(
                "使用中のモデルは削除できません。先に別のモデルへ切り替えてください。".to_string(),
            );
        }

        delete_catalog_model_files(&model_id, &cfg.asr, &cfg.llm)
            .await
            .map_err(|e| e.to_string())?;

        self.model_runtime.lock().remove(&model_id);
        self.emit_setup();
        Ok(self.current_setup_state())
    }

    /// Switch the active ASR or LLM model to an already-downloaded catalog model.
    pub fn activate_model(self: &Arc<Self>, model_id: String) -> Result<AppConfig, String> {
        let mut cfg = self.config.read().clone();

        if let Some(spec) = find_asr_spec_by_id(&model_id) {
            if !is_asr_spec_ready(spec, &cfg.asr) {
                return Err(
                    "未ダウンロードのモデルは選択できません。先にダウンロードしてください。"
                        .to_string(),
                );
            }
            cfg.asr.provider = "embedded_cohere_nano".to_string();
            cfg.asr.model = spec.model_key.to_string();
            cfg.asr.hf_repo = None;
            cfg.asr.local_model_dir = None;
            cfg.asr.external_model_id = None;
            return self.update_config(cfg).map_err(|e| e.to_string());
        }

        if let Some(spec) = find_llm_spec_by_id(&model_id) {
            if !is_llm_spec_ready(spec, &cfg.llm) {
                return Err(
                    "未ダウンロードのモデルは選択できません。先にダウンロードしてください。"
                        .to_string(),
                );
            }
            cfg.llm.provider = "embedded_llama_cpp".to_string();
            cfg.llm.model = spec.model_key.to_string();
            cfg.llm.external_model_id = None;
            return self.update_config(cfg).map_err(|e| e.to_string());
        }

        Err(format!("不明なモデル ID です: {model_id}"))
    }

    pub(crate) async fn preload_active_asr(self: &Arc<Self>) {
        let cfg = self.config.read().clone();
        if !uses_embedded_asr(&cfg.asr) || !is_asr_model_ready(&cfg.asr) {
            return;
        }
        let spec_id = asr_model_spec(&cfg.asr).id;
        let all_ids: Vec<&str> = ASR_MODEL_SPECS.iter().map(|s| s.id).collect();
        let asr = self.asr.read().clone();
        self.run_preload(
            "ASR",
            spec_id,
            &all_ids,
            async move { asr.preload().await },
            |cur| uses_embedded_asr(&cur.asr) && asr_model_spec(&cur.asr).id == spec_id,
        )
        .await;
    }

    pub(crate) async fn preload_active_llm(self: &Arc<Self>) {
        let cfg = self.config.read().clone();
        let spec = llm_model_spec(&cfg.llm);
        if !needs_embedded_llm(&cfg.llm) || !is_llm_spec_ready(spec, &cfg.llm) {
            return;
        }
        let spec_id = spec.id;
        let all_ids: Vec<&str> = LLM_MODEL_SPECS.iter().map(|s| s.id).collect();
        let llm = if cfg.llm.polish_dictation
            && uses_embedded_llm(&cfg.llm.resolved_polish_config())
        {
            self.polish_llm.read().clone()
        } else {
            self.edit_llm.read().clone()
        };
        self.run_preload(
            "LLM",
            spec_id,
            &all_ids,
            async move { llm.preload().await },
            |cur| needs_embedded_llm(&cur.llm) && llm_model_spec(&cur.llm).id == spec_id,
        )
        .await;
    }

    async fn run_preload<Fut, F>(
        self: &Arc<Self>,
        kind_label: &str,
        spec_id: &str,
        catalog_ids: &[&str],
        preload_fut: Fut,
        is_still_active: F,
    ) where
        Fut: Future<Output = anyhow::Result<()>>,
        F: Fn(&AppConfig) -> bool,
    {
        {
            let mut rt = self.model_runtime.lock();
            for &id in catalog_ids {
                let entry = rt.entry(id.to_string()).or_default();
                entry.is_loaded = false;
                entry.is_loading = id == spec_id;
            }
        }
        self.emit_setup();

        let res = preload_fut.await;
        if let Err(ref err) = res {
            warn!(model_id = spec_id, "{kind_label} preload failed: {err}");
        }

        let still_active = is_still_active(&self.config.read());
        {
            let mut rt = self.model_runtime.lock();
            if let Some(entry) = rt.get_mut(spec_id) {
                entry.is_loading = false;
                entry.is_loaded = still_active && res.is_ok();
            }
        }
        self.emit_setup();
        let _ = self.system_status().await;
    }

    fn clear_model_download_state(&self, model_id: &str) {
        let mut rt = self.model_runtime.lock();
        if let Some(entry) = rt.get_mut(model_id) {
            entry.clear_download();
        }
    }

    fn update_model_progress(
        &self,
        model_id: &str,
        status: ModelItemStatus,
        done: u64,
        total: u64,
        speed: u64,
    ) {
        {
            let mut rt = self.model_runtime.lock();
            let entry = rt.entry(model_id.to_string()).or_default();
            entry.download = Some(ModelDownloadProgress {
                status,
                downloaded_bytes: done,
                total_bytes: total,
                speed_bps: speed,
            });
        }
        self.emit_setup();
    }
}
