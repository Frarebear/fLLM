//! Native Studio Pro & Media view:
//! - Pure-Rust Image & Video Generation (`/v1/images/generations`, `/v1/videos/generations`, `/api/studio/media`)
//! - Side-by-Side Model / Sampling Arena (`/v1/chat/completions` A/B runner)
//! - Fine-Tuning Data Recipes (`/api/studio/tune/recipe` -> ChatML / Alpaca / ShareGPT `.jsonl`)

use crate::app::Message;
use crate::models::card;
use crate::theme::{self, Tokens};
use base64::Engine as _;
use iced::widget::{button, column, container, image as img_widget, row, scrollable, text, text_input, Space};
use iced::{Alignment, Element, Font, Length, Task};
use serde_json::{json, Value};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CreateTab {
    #[default]
    Image,
    Video,
    Arena,
    Recipes,
}

#[derive(Debug, Clone)]
pub enum CreateMsg {
    Tab(CreateTab),
    Prompt(String),
    NegativePrompt(String),
    CheckpointPath(String),
    PickCheckpoint,
    CheckpointPicked(Result<Option<String>, String>),
    Size(String),
    Steps(String),
    Cfg(String),
    StepCache(String),
    Seed(String),
    TextEncoder(String),
    TextEncoder2(String),
    Vae(String),
    LoraPath(String),
    LoraStrength(String),
    Frames(String),
    Fps(String),
    VideoQuant(String),
    VideoLowNoise(String),
    VideoFormat(String),
    VideoStartImage(String),
    PickVideoStartImage,
    VideoStartImagePicked(Result<Option<String>, String>),
    CancelVideo,
    VideoCancelled(Result<bool, String>),
    PollVideoStatus,
    /// The next frame of the video in the preview.
    PreviewTick,
    VideoStatusLoaded(Result<(bool, String, usize, usize), String>),
    Generate,
    Generated(Result<GeneratedMedia, String>),
    GalleryLoaded(Result<Vec<GalleryItem>, String>),
    ThumbLoaded(String, Result<Vec<u8>, String>),
    ExportMedia(String),
    ExportPreview,
    MediaExported(Result<String, String>),
    DeleteMedia(String),
    ArenaPrompt(String),
    ArenaModelA(String),
    ArenaTempA(String),
    ArenaModelB(String),
    ArenaTempB(String),
    RefreshArenaModels,
    ArenaModelsLoaded(Result<Vec<ArenaProviderModel>, String>),
    RunArena,
    ArenaDone(Result<(ArenaSide, ArenaSide), String>),
    ArenaPick(&'static str),
    ArenaBlind(bool),
    ApplyMediaPreset(&'static str),
    RecipeFormat(String),
    RecipeSaveAs(String),
    RecipeSystem(String),
    RecipePath(String),
    PickRecipeFile,
    RecipeFilePicked(Result<Option<String>, String>),
    ExtractRecipeFile,
    RecipeExtracted(Result<(String, String), String>),
    RecipeText(String),
    BuildRecipe,
    RecipeDone(Result<RecipeOutput, String>),
    DatasetsLoaded(Result<Vec<DatasetItem>, String>),
    LoadDataset(String),
    DatasetTextLoaded(Result<String, String>),
    DeleteDataset(String),
    RecipeJson(String),
    RecipeCheck,
    RecipeChecked(Result<Value, String>),
    RecipeTestRun,
    RecipeTested(Result<Value, String>),
    RecipeRunJob,
    RecipeJobStarted(Result<String, String>),
    RecipeJobPoll,
    RecipeJobLoaded(Result<Value, String>),
    RecipeCancelJob,
    RecipeResumeJob,
    RecipeDatasetName(String),
    RecipeSearch(String),
    RecipePrevPage,
    RecipeNextPage,
    RecipeStats,
    RecipeStatsLoaded(Result<Value, String>),
    RecipeRowsLoaded(Result<Value, String>),
    RecipeEditRow(String),
    RecipeLine(String),
    RecipeEditText(String),
    RecipeRowEdited(Result<String, String>),
    RecipeDeleteRow(String),
    RecipeRowDeleted(Result<Value, String>),
    RecipeHubDataset(String),
    RecipeUpload,
    RecipeUploaded(Result<Value, String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaProviderModel {
    pub provider: String,
    pub provider_name: String,
    pub id: String,
    pub spec: String,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct DatasetItem {
    pub name: String,
    pub bytes: u64,
    pub examples: u64,
}

#[derive(Debug, Clone)]
pub struct GeneratedMedia {
    pub kind: String,
    pub png_bytes: Vec<u8>,
    /// Frames of a video as RGBA in the size of the preview: `(width, height, bytes)`.
    pub frames: Vec<(u32, u32, Vec<u8>)>,
    pub fps: u32,
    pub file: Option<String>,
    pub summary: String,
    pub gif_url: Option<String>,
    pub avi_url: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GalleryItem {
    pub id: String,
    pub file: String,
    pub kind: String,
    pub prompt: String,
    pub size: String,
    pub family: String,
    pub url: String,
    pub preview_url: String,
    pub avi_url: String,
}

#[derive(Debug, Clone, Default)]
pub struct ArenaSide {
    pub label: String,
    pub text: String,
    pub elapsed_ms: u64,
    pub tokens: u64,
    pub tok_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct RecipeOutput {
    pub examples: u64,
    pub format: String,
    pub saved_path: Option<String>,
    pub preview: String,
}

#[derive(Debug, Clone)]
pub struct CreateState {
    pub tab: CreateTab,
    pub prompt: String,
    pub negative_prompt: String,
    pub checkpoint_path: String,
    pub size: String,
    pub steps: String,
    pub cfg_scale: String,
    pub step_cache: String,
    pub seed: String,
    pub text_encoder: String,
    pub text_encoder_2: String,
    pub vae: String,
    pub lora_path: String,
    pub lora_strength: String,
    pub frames: String,
    pub fps: String,
    pub video_quant: String,
    /// The second transformer file of a Wan2.2 A14B.
    pub video_low_noise: String,
    pub video_format: String,
    pub video_start_image: String,
    pub video_progress: Option<String>,
    pub busy: bool,
    pub error: Option<String>,
    pub media_status: Option<String>,
    pub preview: Option<img_widget::Handle>,
    pub preview_bytes: Option<Vec<u8>>,
    /// The frames of a generated video, played in a loop; empty for a picture.
    pub preview_frames: Vec<img_widget::Handle>,
    pub preview_at: usize,
    pub preview_fps: u32,
    pub preview_file: Option<String>,
    pub preview_info: Option<String>,
    pub gallery: Vec<GalleryItem>,
    pub gallery_thumbs: HashMap<String, img_widget::Handle>,
    pub arena_prompt: String,
    pub arena_model_a: String,
    pub arena_temp_a: String,
    pub arena_model_b: String,
    pub arena_temp_b: String,
    pub arena_providers: Vec<ArenaProviderModel>,
    pub arena_models_busy: bool,
    pub arena_models_note: Option<String>,
    pub arena_blind: bool,
    pub arena_busy: bool,
    pub arena_a: Option<ArenaSide>,
    pub arena_b: Option<ArenaSide>,
    pub arena_winner: Option<String>,
    pub arena_votes_a: u64,
    pub arena_votes_b: u64,
    pub arena_votes_tie: u64,
    pub recipe_format: String,
    pub recipe_save_as: String,
    pub recipe_system: String,
    pub recipe_path: String,
    pub recipe_text: String,
    pub recipe_extract_busy: bool,
    pub recipe_status: Option<String>,
    pub recipe_busy: bool,
    pub recipe_out: Option<RecipeOutput>,
    pub datasets: Vec<DatasetItem>,
    pub recipe_json: String,
    pub recipe_check_text: Option<String>,
    pub recipe_chain: Vec<Value>,
    pub recipe_samples: Vec<(String, String)>,
    pub recipe_job_id: Option<String>,
    pub recipe_job_text: Option<String>,
    pub recipe_job_running: bool,
    pub dataset_name: String,
    pub dataset_search: String,
    pub dataset_page: u64,
    pub dataset_rows_text: Option<String>,
    pub dataset_meta: Option<String>,
    pub recipe_hub_dataset: String,
    pub recipe_edit_text: String,
    pub recipe_line_text: String,
}

impl Default for CreateState {
    fn default() -> Self {
        Self {
            tab: CreateTab::Image,
            prompt: crate::i18n::tr("Architectural studio lighting, metallic ceramic turbine, crisp cobalt sky", &[]),
            negative_prompt: crate::i18n::tr("blurry, watermark", &[]),
            checkpoint_path: String::new(),
            size: "512x512".into(),
            steps: "8".into(),
            cfg_scale: "3.5".into(),
            step_cache: String::new(),
            seed: String::new(),
            text_encoder: String::new(),
            text_encoder_2: String::new(),
            vae: String::new(),
            lora_path: String::new(),
            lora_strength: "1.0".into(),
            frames: "17".into(),
            fps: "16".into(),
            video_quant: String::new(),
            video_low_noise: String::new(),
            video_format: "apng".into(),
            video_start_image: String::new(),
            video_progress: None,
            busy: false,
            error: None,
            media_status: None,
            preview: None,
            preview_bytes: None,
            preview_frames: Vec::new(),
            preview_at: 0,
            preview_fps: 16,
            preview_file: None,
            preview_info: None,
            gallery: Vec::new(),
            gallery_thumbs: HashMap::new(),
            arena_prompt: "Write a concise Rust function that computes top-k softmax probabilities.".into(),
            arena_model_a: "default".into(),
            arena_temp_a: "0.2".into(),
            arena_model_b: "default".into(),
            arena_temp_b: "0.9".into(),
            arena_providers: Vec::new(),
            arena_models_busy: false,
            arena_models_note: None,
            arena_blind: false,
            arena_busy: false,
            arena_a: None,
            arena_b: None,
            arena_winner: None,
            arena_votes_a: 0,
            arena_votes_b: 0,
            arena_votes_tie: 0,
            recipe_format: "chatml".into(),
            recipe_save_as: "custom_dataset.jsonl".into(),
            recipe_system: String::new(),
            recipe_path: String::new(),
            recipe_text: "Q: How does fLLM run Qwen 4?\nA: fLLM translates Qwen4 GGUFs into its pure-Rust DeltaNet + Hyper-Connection + PLE decoder.\n\nData Recipe Example\nPlace knowledge blocks separated by blank lines to export clean JSONL.".into(),
            recipe_extract_busy: false,
            recipe_status: None,
            recipe_busy: false,
            recipe_out: None,
            datasets: Vec::new(),
            recipe_json: "{\"version\": 1, \"name\": \"questions-from-document\", \"blocks\": [{\"id\": \"doc\", \"kind\": \"file\", \"path\": \"document.md\", \"format\": \"document\"}, {\"id\": \"qa\", \"kind\": \"generate\", \"from\": \"doc\", \"provider\": null, \"prompt\": \"Write one question and a short answer.\\n\\n{text}\"}, {\"id\": \"out\", \"kind\": \"output\", \"from\": \"qa\", \"format\": \"messages\"}]}".into(),
            recipe_check_text: None,
            recipe_chain: Vec::new(),
            recipe_samples: Vec::new(),
            recipe_job_id: None,
            recipe_job_text: None,
            recipe_job_running: false,
            dataset_name: String::new(),
            dataset_search: String::new(),
            dataset_page: 1,
            dataset_rows_text: None,
            dataset_meta: None,
            recipe_hub_dataset: String::new(),
            recipe_edit_text: String::new(),
            recipe_line_text: String::new(),
        }
    }
}

pub fn update(state: &mut CreateState, base: &str, msg: CreateMsg) -> Task<Message> {
    match msg {
        CreateMsg::Tab(t) => {
            state.tab = t;
            state.error = None;
            if matches!(t, CreateTab::Image | CreateTab::Video) {
                return Task::perform(fetch_gallery(base.to_owned()), |r| Message::Create(CreateMsg::GalleryLoaded(r)));
            }
            if t == CreateTab::Arena {
                state.arena_models_busy = true;
                return Task::perform(fetch_provider_models(base.to_owned()), |r| Message::Create(CreateMsg::ArenaModelsLoaded(r)));
            }
            if t == CreateTab::Recipes {
                return Task::perform(fetch_datasets(base.to_owned()), |r| Message::Create(CreateMsg::DatasetsLoaded(r)));
            }
            Task::none()
        }
        CreateMsg::Prompt(v) => { state.prompt = v; Task::none() }
        CreateMsg::NegativePrompt(v) => { state.negative_prompt = v; Task::none() }
        CreateMsg::CheckpointPath(v) => { state.checkpoint_path = v; Task::none() }
        CreateMsg::PickCheckpoint => {
            Task::perform(crate::modelpicker::pick(base.to_owned(), "folder"), |r| Message::Create(CreateMsg::CheckpointPicked(r)))
        }
        CreateMsg::CheckpointPicked(Ok(Some(path))) => {
            state.checkpoint_path = path;
            Task::none()
        }
        CreateMsg::CheckpointPicked(Ok(None)) => Task::none(),
        CreateMsg::CheckpointPicked(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::Size(v) => { state.size = v; Task::none() }
        CreateMsg::Steps(v) => { state.steps = v; Task::none() }
        CreateMsg::Cfg(v) => { state.cfg_scale = v; Task::none() }
        CreateMsg::StepCache(v) => { state.step_cache = v; Task::none() }
        CreateMsg::Seed(v) => { state.seed = v; Task::none() }
        CreateMsg::TextEncoder(v) => { state.text_encoder = v; Task::none() }
        CreateMsg::TextEncoder2(v) => { state.text_encoder_2 = v; Task::none() }
        CreateMsg::Vae(v) => { state.vae = v; Task::none() }
        CreateMsg::LoraPath(v) => { state.lora_path = v; Task::none() }
        CreateMsg::LoraStrength(v) => { state.lora_strength = v; Task::none() }
        CreateMsg::Frames(v) => { state.frames = v; Task::none() }
        CreateMsg::Fps(v) => { state.fps = v; Task::none() }
        CreateMsg::VideoQuant(v) => { state.video_quant = v; Task::none() }
        CreateMsg::VideoLowNoise(v) => { state.video_low_noise = v; Task::none() }
        CreateMsg::VideoFormat(v) => { state.video_format = v; Task::none() }
        CreateMsg::VideoStartImage(v) => { state.video_start_image = v; Task::none() }
        CreateMsg::PickVideoStartImage => {
            Task::perform(crate::modelpicker::pick(base.to_owned(), "file"), |r| Message::Create(CreateMsg::VideoStartImagePicked(r)))
        }
        CreateMsg::VideoStartImagePicked(Ok(Some(path))) => {
            state.video_start_image = path;
            Task::none()
        }
        CreateMsg::VideoStartImagePicked(Ok(None)) => Task::none(),
        CreateMsg::VideoStartImagePicked(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::CancelVideo => {
            state.video_progress = Some("Cancelling…".into());
            let b = base.to_owned();
            Task::perform(cancel_video_job(b), |r| Message::Create(CreateMsg::VideoCancelled(r)))
        }
        CreateMsg::VideoCancelled(Ok(true)) => {
            state.video_progress = Some(crate::i18n::tr("Cancellation requested…", &[]));
            Task::none()
        }
        CreateMsg::VideoCancelled(Ok(false)) => {
            state.video_progress = Some(crate::i18n::tr("No active video job", &[]));
            Task::none()
        }
        CreateMsg::VideoCancelled(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::PollVideoStatus => {
            if !state.busy || state.tab != CreateTab::Video {
                return Task::none();
            }
            let b = base.to_owned();
            Task::perform(fetch_video_status(b), |r| Message::Create(CreateMsg::VideoStatusLoaded(r)))
        }
        CreateMsg::VideoStatusLoaded(Ok((running, stage, step, total))) => {
            if state.busy && !running {
                // (the server has not taken the request yet, or its answer is on the way)
                return poll_video_later(base);
            }
            if state.busy {
                state.video_progress = Some(if stage == "denoise" && total > 0 {
                    crate::i18n::tr("Denoising step {0}/{1}", &[crate::app::group(step as u64), crate::app::group(total as u64)])
                } else if !stage.is_empty() {
                    crate::i18n::tr("Stage: {0}", std::slice::from_ref(&stage))
                } else {
                    "Running…".into()
                });
                return poll_video_later(base);
            }
            Task::none()
        }
        // (one answer that got lost must not end the progress of a video that takes minutes)
        CreateMsg::VideoStatusLoaded(Err(_)) => if state.busy { poll_video_later(base) } else { Task::none() },
        CreateMsg::PreviewTick => {
            if !state.preview_frames.is_empty() {
                state.preview_at = (state.preview_at + 1) % state.preview_frames.len();
                state.preview = Some(state.preview_frames[state.preview_at].clone());
            }
            Task::none()
        }
        CreateMsg::ApplyMediaPreset(preset) => {
            match preset {
                "square_512" => { state.size = "512x512".into(); state.steps = "8".into(); }
                "portrait" => { state.size = "512x768".into(); state.steps = "12".into(); }
                "hd_1024" => { state.size = "1024x1024".into(); state.steps = "8".into(); }
                "quality" => { state.steps = "20".into(); state.cfg_scale = "3.5".into(); }
                "wan_832x480" => { state.size = "832x480".into(); state.frames = "17".into(); state.fps = "16".into(); state.steps = "20".into(); state.cfg_scale = "5.0".into(); }
                "wan_1280x704" => { state.size = "1280x704".into(); state.frames = "33".into(); state.fps = "16".into(); state.steps = "20".into(); state.cfg_scale = "5.0".into(); }
                "wan_fast" => { state.size = "512x512".into(); state.frames = "9".into(); state.fps = "16".into(); state.steps = "10".into(); state.cfg_scale = "5.0".into(); }
                _ => {}
            }
            Task::none()
        }
        CreateMsg::Generate => {
            if state.busy {
                return Task::none();
            }
            let is_video = state.tab == CreateTab::Video;
            if state.checkpoint_path.trim().is_empty() {
                state.error = Some(if is_video {
                    crate::i18n::tr("Specify a local Wan diffusers directory, single file, or Hugging Face repo id (e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers).", &[])
                } else {
                    crate::i18n::tr("Specify a local diffusers directory path or Hugging Face repo id (e.g. Tongyi-MAI/Z-Image-Turbo).", &[])
                });
                return Task::none();
            }
            let start_image = state.video_start_image.trim();
            if is_video && !start_image.is_empty() {
                if let Err(e) = std::fs::metadata(start_image).and_then(|_| std::fs::File::open(start_image)) {
                    state.error = Some(crate::i18n::tr("The start image {0} cannot be read: {1}", &[start_image.to_string(), e.to_string()]));
                    return Task::none();
                }
            }
            state.busy = true;
            state.error = None;
            state.media_status = None;
            state.video_progress = is_video.then(|| crate::i18n::tr("Starting Wan pipeline…", &[]));
            let req = build_media_body(state);
            let url = base.to_owned();
            let gen_task = Task::perform(run_generate(url.clone(), is_video, req), |r| Message::Create(CreateMsg::Generated(r)));
            if is_video {
                return Task::batch([gen_task, poll_video_later(&url)]);
            }
            gen_task
        }
        CreateMsg::Generated(res) => {
            state.busy = false;
            state.video_progress = None;
            match res {
                Ok(out) => {
                    state.preview_fps = out.fps;
                    state.preview_at = 0;
                    state.preview_frames = out.frames.into_iter().map(|(w, h, rgba)| img_widget::Handle::from_rgba(w, h, rgba)).collect();
                    state.preview = if let Some(first) = state.preview_frames.first() {
                        Some(first.clone())
                    } else if out.png_bytes.is_empty() {
                        None
                    } else {
                        Some(img_widget::Handle::from_bytes(out.png_bytes.clone()))
                    };
                    state.preview_bytes = (!out.png_bytes.is_empty()).then_some(out.png_bytes);
                    state.preview_file = out.file;
                    let extra = match (&out.gif_url, &out.avi_url) {
                        (Some(g), Some(a)) => crate::i18n::tr(" · URL: {0} · AVI: {1}", &[g.clone(), a.clone()]),
                        (Some(g), None) => crate::i18n::tr(" · URL: {0}", std::slice::from_ref(g)),
                        _ => String::new(),
                    };
                    state.preview_info = Some(format!("{}{}", out.summary, extra));
                    return Task::perform(fetch_gallery(base.to_owned()), |r| Message::Create(CreateMsg::GalleryLoaded(r)));
                }
                Err(e) => state.error = Some(e),
            }
            Task::none()
        }
        CreateMsg::GalleryLoaded(Ok(items)) => {
            let mut tasks = Vec::new();
            for item in items.iter().take(6) {
                if !state.gallery_thumbs.contains_key(&item.file) {
                    if let Some(path) = thumb_path_for(item) {
                        let key = item.file.clone();
                        let b = base.to_owned();
                        tasks.push(Task::perform(fetch_bytes(b, path), move |r| {
                            Message::Create(CreateMsg::ThumbLoaded(key.clone(), r))
                        }));
                    }
                }
            }
            // Drop cached thumbs for deleted entries so memory stays bounded.
            state.gallery_thumbs.retain(|k, _| items.iter().any(|it| it.file == *k));
            state.gallery = items;
            Task::batch(tasks)
        }
        CreateMsg::GalleryLoaded(Err(_)) => Task::none(),
        CreateMsg::ThumbLoaded(file, Ok(bytes)) => {
            state.gallery_thumbs.insert(file, img_widget::Handle::from_bytes(bytes));
            Task::none()
        }
        CreateMsg::ThumbLoaded(_, Err(_)) => Task::none(),
        CreateMsg::ExportMedia(file) => {
            state.error = None;
            state.media_status = None;
            Task::perform(download_media_to_disk(base.to_owned(), file), |r| Message::Create(CreateMsg::MediaExported(r)))
        }
        CreateMsg::ExportPreview => {
            state.error = None;
            state.media_status = None;
            let Some(bytes) = state.preview_bytes.clone() else {
                return Task::none();
            };
            let name = state
                .preview_file
                .clone()
                .filter(|f| !f.trim().is_empty())
                .unwrap_or_else(|| "fllm_preview.png".to_owned());
            Task::perform(async move { save_media_bytes(&downloads_dir(), &name, &bytes) }, |r| {
                Message::Create(CreateMsg::MediaExported(r))
            })
        }
        CreateMsg::MediaExported(Ok(path)) => {
            state.media_status = Some(crate::i18n::tr("Saved to {0}", std::slice::from_ref(&path)));
            Task::none()
        }
        CreateMsg::MediaExported(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::DeleteMedia(file) => {
            let url = base.to_owned();
            state.gallery_thumbs.remove(&file);
            Task::perform(delete_gallery_item(url, file), |r| Message::Create(CreateMsg::GalleryLoaded(r)))
        }
        CreateMsg::ArenaPrompt(v) => { state.arena_prompt = v; Task::none() }
        CreateMsg::ArenaModelA(v) => { state.arena_model_a = v; Task::none() }
        CreateMsg::ArenaTempA(v) => { state.arena_temp_a = v; Task::none() }
        CreateMsg::ArenaModelB(v) => { state.arena_model_b = v; Task::none() }
        CreateMsg::ArenaTempB(v) => { state.arena_temp_b = v; Task::none() }
        CreateMsg::RefreshArenaModels => {
            if state.arena_models_busy {
                return Task::none();
            }
            state.arena_models_busy = true;
            state.arena_models_note = None;
            Task::perform(fetch_provider_models(base.to_owned()), |r| Message::Create(CreateMsg::ArenaModelsLoaded(r)))
        }
        CreateMsg::ArenaModelsLoaded(Ok(models)) => {
            state.arena_models_busy = false;
            state.arena_models_note = Some(if models.is_empty() {
                crate::i18n::tr("No cloud/external provider models configured. Configure them in Settings -> Providers or use 'default' for the loaded local model.", &[])
            } else {
                crate::i18n::tr("{0} external provider model(s) ready — click a chip below to assign Side A or Side B.", std::slice::from_ref(&crate::app::group(models.len() as u64)))
            });
            state.arena_providers = models;
            Task::none()
        }
        CreateMsg::ArenaModelsLoaded(Err(e)) => {
            state.arena_models_busy = false;
            state.arena_models_note = Some(crate::i18n::tr("Could not load provider models: {0}", std::slice::from_ref(&e)));
            Task::none()
        }
        CreateMsg::ArenaBlind(v) => { state.arena_blind = v; Task::none() }
        CreateMsg::RunArena => {
            if state.arena_busy || state.arena_prompt.trim().is_empty() {
                return Task::none();
            }
            state.arena_busy = true;
            state.error = None;
            state.arena_winner = None;
            let b = base.to_owned();
            let prompt = state.arena_prompt.clone();
            let ma = state.arena_model_a.clone();
            let ta = state.arena_temp_a.trim().parse::<f64>().unwrap_or(0.2);
            let mb = state.arena_model_b.clone();
            let tb = state.arena_temp_b.trim().parse::<f64>().unwrap_or(0.9);
            Task::perform(run_arena(b, prompt, ma, ta, mb, tb), |r| Message::Create(CreateMsg::ArenaDone(r)))
        }
        CreateMsg::ArenaDone(Ok((a, b))) => {
            state.arena_busy = false;
            state.arena_a = Some(a);
            state.arena_b = Some(b);
            Task::none()
        }
        CreateMsg::ArenaDone(Err(e)) => {
            state.arena_busy = false;
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::ArenaPick(who) => {
            if state.arena_winner.as_deref() == Some(who) {
                return Task::none();
            }
            match state.arena_winner.as_deref() {
                Some("Side A") => state.arena_votes_a = state.arena_votes_a.saturating_sub(1),
                Some("Side B") => state.arena_votes_b = state.arena_votes_b.saturating_sub(1),
                Some("Tie") => state.arena_votes_tie = state.arena_votes_tie.saturating_sub(1),
                _ => {}
            }
            match who {
                "Side A" => state.arena_votes_a += 1,
                "Side B" => state.arena_votes_b += 1,
                "Tie" => state.arena_votes_tie += 1,
                _ => {}
            }
            state.arena_winner = Some(who.to_owned());
            Task::none()
        }
        CreateMsg::RecipeFormat(v) => { state.recipe_format = v; Task::none() }
        CreateMsg::RecipeSaveAs(v) => { state.recipe_save_as = v; Task::none() }
        CreateMsg::RecipeSystem(v) => { state.recipe_system = v; Task::none() }
        CreateMsg::RecipePath(v) => { state.recipe_path = v; Task::none() }
        CreateMsg::PickRecipeFile => {
            Task::perform(crate::modelpicker::pick(base.to_owned(), "file"), |r| Message::Create(CreateMsg::RecipeFilePicked(r)))
        }
        CreateMsg::RecipeFilePicked(Ok(Some(path))) => {
            state.recipe_path = path;
            state.recipe_status = None;
            Task::none()
        }
        CreateMsg::RecipeFilePicked(Ok(None)) => Task::none(),
        CreateMsg::RecipeFilePicked(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::ExtractRecipeFile => {
            if state.recipe_extract_busy || state.recipe_path.trim().is_empty() {
                return Task::none();
            }
            state.recipe_extract_busy = true;
            state.error = None;
            state.recipe_status = None;
            let path = state.recipe_path.trim().to_owned();
            Task::perform(extract_recipe_file(base.to_owned(), path), |r| Message::Create(CreateMsg::RecipeExtracted(r)))
        }
        CreateMsg::RecipeExtracted(Ok((text, note))) => {
            state.recipe_extract_busy = false;
            state.recipe_text = text;
            state.recipe_status = Some(note);
            Task::none()
        }
        CreateMsg::RecipeExtracted(Err(e)) => {
            state.recipe_extract_busy = false;
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::RecipeText(v) => { state.recipe_text = v; Task::none() }
        CreateMsg::BuildRecipe => {
            if state.recipe_busy {
                return Task::none();
            }
            state.recipe_busy = true;
            state.error = None;
            let mut body = json!({
                "format": state.recipe_format,
                "save_as": state.recipe_save_as,
                "path": state.recipe_path,
                "text": state.recipe_text,
            });
            if !state.recipe_system.trim().is_empty() {
                body["system"] = json!(state.recipe_system.trim());
            }
            Task::perform(run_recipe(base.to_owned(), body), |r| Message::Create(CreateMsg::RecipeDone(r)))
        }
        CreateMsg::RecipeDone(Ok(out)) => {
            state.recipe_busy = false;
            state.recipe_out = Some(out);
            Task::perform(fetch_datasets(base.to_owned()), |r| Message::Create(CreateMsg::DatasetsLoaded(r)))
        }
        CreateMsg::RecipeDone(Err(e)) => {
            state.recipe_busy = false;
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::DatasetsLoaded(Ok(list)) => {
            state.datasets = list;
            Task::none()
        }
        CreateMsg::DatasetsLoaded(Err(_)) => Task::none(),
        CreateMsg::LoadDataset(name) => {
            state.error = None;
            Task::perform(load_dataset_text(base.to_owned(), name), |r| Message::Create(CreateMsg::DatasetTextLoaded(r)))
        }
        CreateMsg::DatasetTextLoaded(Ok(txt)) => {
            state.recipe_out = Some(RecipeOutput {
                examples: txt.lines().filter(|l| !l.trim().is_empty()).count() as u64,
                format: state.recipe_format.clone(),
                saved_path: None,
                preview: txt.lines().take(10).collect::<Vec<_>>().join("\n"),
            });
            Task::none()
        }
        CreateMsg::DatasetTextLoaded(Err(e)) => {
            state.error = Some(e);
            Task::none()
        }
        CreateMsg::DeleteDataset(name) => {
            Task::perform(delete_dataset_item(base.to_owned(), name), |r| Message::Create(CreateMsg::DatasetsLoaded(r)))
        }
        CreateMsg::RecipeJson(v) => { state.recipe_json = v; Task::none() }
        CreateMsg::RecipeCheck => {
            match parse_recipe_json(&state.recipe_json) {
                Ok(recipe) => Task::perform(recipe_post(base.to_owned(), "/api/studio/recipes/check".into(), recipe), |r| Message::Create(CreateMsg::RecipeChecked(r))),
                Err(e) => { state.recipe_check_text = Some(e); Task::none() }
            }
        }
        CreateMsg::RecipeChecked(Ok(v)) => {
            state.recipe_chain = v.get("blocks").and_then(Value::as_array).cloned().unwrap_or_default();
            let issues = v.get("issues").and_then(Value::as_array).cloned().unwrap_or_default();
            state.recipe_check_text = Some(if issues.is_empty() {
                let external = v.get("external").and_then(Value::as_array).cloned().unwrap_or_default();
                let list: Vec<String> = external.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect();
                crate::i18n::tr("Recipe checks out. It will use: {0}", &[if list.is_empty() { crate::i18n::tr("no web addresses, providers or extra files", &[]) } else { list.join(", ") }])
            } else {
                issues.iter().map(|i| format!("{}: {}", i["block"].as_str().unwrap_or(""), i["message"].as_str().unwrap_or(""))).collect::<Vec<_>>().join("\n")
            });
            Task::none()
        }
        CreateMsg::RecipeChecked(Err(e)) => { state.recipe_check_text = Some(e); Task::none() }
        CreateMsg::RecipeTestRun => {
            match parse_recipe_json(&state.recipe_json) {
                Ok(recipe) => Task::perform(recipe_post(base.to_owned(), "/api/studio/recipes/test".into(), recipe), |r| Message::Create(CreateMsg::RecipeTested(r))),
                Err(e) => { state.recipe_check_text = Some(e); Task::none() }
            }
        }
        CreateMsg::RecipeTested(Ok(v)) => {
            if v.get("ok").and_then(Value::as_bool) == Some(false) {
                state.recipe_chain = v.get("blocks").and_then(Value::as_array).cloned().unwrap_or_default();
                let issues = v.get("issues").and_then(Value::as_array).cloned().unwrap_or_default();
                state.recipe_check_text = Some(issues.iter().map(|i| format!("{}: {}", i["block"].as_str().unwrap_or(""), i["message"].as_str().unwrap_or(""))).collect::<Vec<_>>().join("\n"));
                return Task::none();
            }
            state.recipe_check_text = Some(crate::i18n::tr("Test run: {0} rows, {1} problems", &[v["rows"].as_u64().unwrap_or(0).to_string(), v["problems"].as_u64().unwrap_or(0).to_string()]));
            state.recipe_samples = v.get("samples").and_then(Value::as_array).cloned().unwrap_or_default().iter().map(|s| {
                let first = s["rows"].as_array().and_then(|a| a.first()).map(|x| x.to_string()).unwrap_or_default();
                (s["block"].as_str().unwrap_or_default().to_owned(), first)
            }).collect();
            if let Some(preview) = v.get("preview").and_then(Value::as_array) {
                state.recipe_out = Some(RecipeOutput { examples: v["rows"].as_u64().unwrap_or(0), format: "messages".into(), saved_path: None, preview: preview.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("\n") });
            }
            Task::none()
        }
        CreateMsg::RecipeTested(Err(e)) => { state.recipe_check_text = Some(e); Task::none() }
        CreateMsg::RecipeRunJob => {
            match parse_recipe_json(&state.recipe_json) {
                Ok(recipe) => {
                    let output = if state.recipe_save_as.trim().is_empty() { "recipe-output.jsonl".to_owned() } else { state.recipe_save_as.trim().to_owned() };
                    Task::perform(recipe_start_job(base.to_owned(), recipe, output), |r| Message::Create(CreateMsg::RecipeJobStarted(r)))
                }
                Err(e) => { state.recipe_check_text = Some(e); Task::none() }
            }
        }
        CreateMsg::RecipeJobStarted(Ok(id)) => {
            state.recipe_job_id = Some(id);
            state.recipe_job_running = true;
            poll_recipe_job_later(base)
        }
        CreateMsg::RecipeJobStarted(Err(e)) => { state.error = Some(e); Task::none() }
        CreateMsg::RecipeJobPoll => {
            if !state.recipe_job_running { return Task::none(); }
            match &state.recipe_job_id {
                Some(id) => Task::perform(recipe_get(base.to_owned(), format!("/api/studio/recipes/jobs/{id}")), |r| Message::Create(CreateMsg::RecipeJobLoaded(r))),
                None => Task::none(),
            }
        }
        CreateMsg::RecipeJobLoaded(Ok(v)) => {
            let status = v["status"].as_str().unwrap_or_default().to_owned();
            let p = &v["progress"];
            state.recipe_job_text = Some(if status == "running" {
                crate::i18n::tr("Running: {0} ({1}) — {2} kept, {3} problems", &[p["block"].as_str().unwrap_or_default().to_owned(), p["kind"].as_str().unwrap_or_default().to_owned(), p["kept"].as_u64().unwrap_or(0).to_string(), p["problems"].as_u64().unwrap_or(0).to_string()])
            } else {
                format!("{status}{}", v["error"].as_str().map(|e| format!(": {e}")).unwrap_or_default())
            });
            if status == "running" || status == "queued" {
                return poll_recipe_job_later(base);
            }
            state.recipe_job_running = false;
            if status == "done" {
                if let Some(out) = v["output"].as_str() { state.dataset_name = out.trim_end_matches(".jsonl").to_owned(); }
                let b = base.to_owned();
                return Task::batch([
                    Task::perform(fetch_datasets(b.clone()), |r| Message::Create(CreateMsg::DatasetsLoaded(r))),
                    Task::perform(recipe_load_rows(b, state.dataset_name.clone(), state.dataset_page, state.dataset_search.clone()), |r| Message::Create(CreateMsg::RecipeRowsLoaded(r))),
                ]);
            }
            Task::none()
        }
        CreateMsg::RecipeJobLoaded(Err(_)) => if state.recipe_job_running { poll_recipe_job_later(base) } else { Task::none() },
        CreateMsg::RecipeCancelJob => {
            match &state.recipe_job_id {
                Some(id) => Task::perform(recipe_post(base.to_owned(), format!("/api/studio/recipes/jobs/{id}/cancel"), json!({})), |r| Message::Create(CreateMsg::RecipeJobLoaded(r))),
                None => Task::none(),
            }
        }
        CreateMsg::RecipeResumeJob => {
            let b = base.to_owned();
            let fallback = state.recipe_job_id.clone();
            Task::perform(recipe_resume(b, fallback), |r| Message::Create(CreateMsg::RecipeJobStarted(r)))
        }
        CreateMsg::RecipeDatasetName(v) => { state.dataset_name = v; state.dataset_page = 1; Task::none() }
        CreateMsg::RecipeSearch(v) => {
            state.dataset_search = v;
            state.dataset_page = 1;
            if state.dataset_name.trim().is_empty() { return Task::none(); }
            Task::perform(recipe_load_rows(base.to_owned(), state.dataset_name.clone(), 1, state.dataset_search.clone()), |r| Message::Create(CreateMsg::RecipeRowsLoaded(r)))
        }
        CreateMsg::RecipePrevPage => {
            state.dataset_page = state.dataset_page.saturating_sub(1).max(1);
            Task::perform(recipe_load_rows(base.to_owned(), state.dataset_name.clone(), state.dataset_page, state.dataset_search.clone()), |r| Message::Create(CreateMsg::RecipeRowsLoaded(r)))
        }
        CreateMsg::RecipeNextPage => {
            state.dataset_page += 1;
            Task::perform(recipe_load_rows(base.to_owned(), state.dataset_name.clone(), state.dataset_page, state.dataset_search.clone()), |r| Message::Create(CreateMsg::RecipeRowsLoaded(r)))
        }
        CreateMsg::RecipeStats => {
            let name = if state.dataset_name.trim().is_empty() { state.recipe_save_as.trim().trim_end_matches(".jsonl").to_owned() } else { state.dataset_name.clone() };
            Task::perform(recipe_get(base.to_owned(), format!("/api/studio/recipes/datasets/{}/stats?max_tokens=2048", crate::modelpicker::urlencode(&name))), |r| Message::Create(CreateMsg::RecipeStatsLoaded(r)))
        }
        CreateMsg::RecipeStatsLoaded(Ok(v)) => {
            state.dataset_meta = Some(if v["tokens_known_rows"].as_u64().unwrap_or(0) > 0 {
                crate::i18n::tr("{0} rows · {1} tokens in total, {2} per row on average; {3} rows ({4}%) are over {5} tokens", &[v["rows"].as_u64().unwrap_or(0).to_string(), v["total_tokens"].as_u64().unwrap_or(0).to_string(), format!("{:.0}", v["mean_tokens"].as_f64().unwrap_or(0.0)), v["rows_over_max_tokens"].as_u64().unwrap_or(0).to_string(), format!("{:.0}", v["share_over_max_tokens"].as_f64().unwrap_or(0.0) * 100.0), v["max_tokens"].as_u64().unwrap_or(0).to_string()])
            } else {
                crate::i18n::tr("{0} rows · no model is loaded, so token counts use characters: {1} characters", &[v["rows"].as_u64().unwrap_or(0).to_string(), v["characters"].as_u64().unwrap_or(0).to_string()])
            });
            if state.dataset_name.trim().is_empty() {
                if let Some(n) = v["name"].as_str() { state.dataset_name = n.trim_end_matches(".jsonl").to_owned(); }
            }
            Task::perform(recipe_load_rows(base.to_owned(), state.dataset_name.clone(), state.dataset_page, state.dataset_search.clone()), |r| Message::Create(CreateMsg::RecipeRowsLoaded(r)))
        }
        CreateMsg::RecipeStatsLoaded(Err(e)) => { state.dataset_meta = Some(e); Task::none() }
        CreateMsg::RecipeRowsLoaded(Ok(v)) => {
            state.dataset_rows_text = Some(v.get("rows").and_then(Value::as_array).cloned().unwrap_or_default().iter().map(|r| format!("{}: {}", r["line"].as_u64().unwrap_or(0), r["row"])).collect::<Vec<_>>().join("\n"));
            state.dataset_meta = Some(crate::i18n::tr("Page {0} of {1} · {2} rows match", &[v["page"].as_u64().unwrap_or(1).to_string(), v["pages"].as_u64().unwrap_or(1).to_string(), v["matched"].as_u64().unwrap_or(0).to_string()]));
            Task::none()
        }
        CreateMsg::RecipeRowsLoaded(Err(e)) => { state.dataset_meta = Some(e); Task::none() }
        CreateMsg::RecipeEditText(v) => { state.recipe_edit_text = v; Task::none() }
        CreateMsg::RecipeLine(v) => { state.recipe_line_text = v; Task::none() }
        CreateMsg::RecipeEditRow(line) => {
            // The edit box holds the row JSON (prefilled from the loaded page when the user
            // pressed Edit on it); on the second press the edited JSON is sent as the new row.
            let edited = state.recipe_edit_text.trim().to_owned();
            if edited.is_empty() {
                // Prefill with the current line's JSON from the loaded page text.
                let needle = format!("{line}: ");
                let current = state.dataset_rows_text.as_deref().unwrap_or_default().lines().find(|l| l.starts_with(&needle)).map(|l| l[needle.len()..].to_owned()).unwrap_or_default();
                state.recipe_edit_text = current;
                state.dataset_meta = Some(crate::i18n::tr("Row {0} loaded into the edit box; change it and press Edit row again.", &[line]));
                return Task::none();
            }
            match serde_json::from_str::<Value>(&edited) {
                Ok(row) if row.is_object() => {
                    let name = state.dataset_name.trim_end_matches(".jsonl").to_owned();
                    Task::perform(recipe_put_row(base.to_owned(), name, line, row), |r| Message::Create(CreateMsg::RecipeRowEdited(r)))
                }
                _ => {
                    state.dataset_meta = Some(crate::i18n::tr("The row edit is not a JSON object.", &[]));
                    state.recipe_edit_text = String::new();
                    Task::none()
                }
            }
        }
        CreateMsg::RecipeRowEdited(Ok(msg)) => { state.recipe_edit_text = String::new(); state.dataset_meta = Some(msg); Task::perform(recipe_load_rows(base.to_owned(), state.dataset_name.clone(), state.dataset_page, state.dataset_search.clone()), |r| Message::Create(CreateMsg::RecipeRowsLoaded(r))) }
        CreateMsg::RecipeRowEdited(Err(e)) => { state.dataset_meta = Some(e); Task::none() }
        CreateMsg::RecipeDeleteRow(line) => {
            let name = state.dataset_name.trim_end_matches(".jsonl").to_owned();
            Task::perform(recipe_delete_row(base.to_owned(), name, line), |r| Message::Create(CreateMsg::RecipeRowDeleted(r)))
        }
        CreateMsg::RecipeRowDeleted(Ok(v)) => {
            state.dataset_meta = Some(crate::i18n::tr("Page {0} of {1} · {2} rows match", &[v["page"].as_u64().unwrap_or(1).to_string(), v["pages"].as_u64().unwrap_or(1).to_string(), v["matched"].as_u64().unwrap_or(0).to_string()]));
            state.dataset_rows_text = Some(v.get("rows").and_then(Value::as_array).cloned().unwrap_or_default().iter().map(|r| format!("{}: {}", r["line"].as_u64().unwrap_or(0), r["row"])).collect::<Vec<_>>().join("\n"));
            Task::none()
        }
        CreateMsg::RecipeRowDeleted(Err(e)) => { state.dataset_meta = Some(e); Task::none() }
        CreateMsg::RecipeHubDataset(v) => { state.recipe_hub_dataset = v; Task::none() }
        CreateMsg::RecipeUpload => {
            let name = if state.dataset_name.trim().is_empty() { state.recipe_save_as.trim().trim_end_matches(".jsonl").to_owned() } else { state.dataset_name.trim_end_matches(".jsonl").to_owned() };
            Task::perform(recipe_post(base.to_owned(), format!("/api/studio/recipes/datasets/{}/upload", crate::modelpicker::urlencode(&name)), json!({"dataset": state.recipe_hub_dataset.trim()})), |r| Message::Create(CreateMsg::RecipeUploaded(r)))
        }
        CreateMsg::RecipeUploaded(Ok(_v)) => { state.dataset_meta = Some(crate::i18n::tr("Uploaded to {0}", std::slice::from_ref(&state.recipe_hub_dataset))); Task::none() }
        CreateMsg::RecipeUploaded(Err(e)) => { state.dataset_meta = Some(e); Task::none() }
    }
}

fn parse_recipe_json(text: &str) -> Result<Value, String> {
    serde_json::from_str(text).map_err(|e| crate::i18n::tr("The recipe is not valid JSON: {0}", &[e.to_string()]))
}

async fn recipe_post(base: String, path: String, body: Value) -> Result<Value, String> {
    crate::models::post(&base, &path, body).await.map_err(|e| e.to_string())
}

async fn recipe_get(base: String, path: String) -> Result<Value, String> {
    crate::models::get_json(&base, &path).await.map_err(|e| e.to_string())
}

async fn recipe_start_job(base: String, recipe: Value, output: String) -> Result<String, String> {
    let v = crate::models::post(&base, "/api/studio/recipes/run", json!({"recipe": recipe, "output": output})).await.map_err(|e| e.to_string())?;
    v["id"].as_str().map(str::to_owned).ok_or_else(|| crate::i18n::tr("the server did not answer with a job id", &[]))
}

async fn recipe_resume(base: String, known: Option<String>) -> Result<String, String> {
    if let Some(id) = known {
        let v = crate::models::post(&base, &format!("/api/studio/recipes/jobs/{id}/resume"), json!({})).await.map_err(|e| e.to_string())?;
        return v["id"].as_str().map(str::to_owned).ok_or_else(|| crate::i18n::tr("the server did not answer with a job id", &[]));
    }
    let jobs = crate::models::get_json(&base, "/api/studio/recipes/jobs").await.map_err(|e| e.to_string())?;
    let id = jobs["jobs"].as_array().and_then(|list| list.iter().find(|j| matches!(j["status"].as_str(), Some("cancelled" | "failed")))).and_then(|j| j["id"].as_str()).ok_or_else(|| crate::i18n::tr("No cancelled run to resume.", &[]))?.to_owned();
    let v = crate::models::post(&base, &format!("/api/studio/recipes/jobs/{id}/resume"), json!({})).await.map_err(|e| e.to_string())?;
    v["id"].as_str().map(str::to_owned).ok_or_else(|| crate::i18n::tr("the server did not answer with a job id", &[]))
}

async fn recipe_load_rows(base: String, name: String, page: u64, query: String) -> Result<Value, String> {
    let clean = name.trim().trim_end_matches(".jsonl");
    if clean.is_empty() {
        return Err(crate::i18n::tr("Build or pick a dataset first.", &[]));
    }
    let path = format!("/api/studio/recipes/datasets/{}/rows?page={page}&per_page=25&q={}", crate::modelpicker::urlencode(clean), crate::modelpicker::urlencode(&query));
    crate::models::get_json(&base, &path).await.map_err(|e| e.to_string())
}

async fn recipe_put_row(base: String, name: String, line: String, row: Value) -> Result<String, String> {
    let url = format!("{base}/api/studio/recipes/datasets/{}/rows/{line}", crate::modelpicker::urlencode(&name));
    let resp = reqwest::Client::new().put(&url).json(&json!({"row": row})).send().await.map_err(|e| crate::i18n::tr("no server at {0}: {1}", &[base.clone(), e.to_string()]))?;
    if !resp.status().is_success() {
        return Err(crate::i18n::tr("the server answered {0}", &[resp.status().to_string()]));
    }
    Ok(crate::i18n::tr("Row {0} saved.", &[line]))
}

async fn recipe_delete_row(base: String, name: String, line: String) -> Result<Value, String> {
    let url = format!("{base}/api/studio/recipes/datasets/{}/rows/{line}", crate::modelpicker::urlencode(&name));
    let resp = reqwest::Client::new().delete(&url).send().await.map_err(|e| crate::i18n::tr("no server at {0}: {1}", &[base.clone(), e.to_string()]))?;
    if !resp.status().is_success() {
        return Err(crate::i18n::tr("the server answered {0}", &[resp.status().to_string()]));
    }
    recipe_load_rows(base, name, 1, String::new()).await
}

fn poll_recipe_job_later(base: &str) -> Task<Message> {
    let base = base.to_owned();
    Task::perform(
        async move {
            tokio::time::sleep(std::time::Duration::from_millis(900)).await;
            base
        },
        |_| Message::Create(CreateMsg::RecipeJobPoll),
    )
}

pub fn build_media_body(state: &CreateState) -> Value {
    let mut body = json!({
        "prompt": state.prompt,
        "negative_prompt": state.negative_prompt,
        "size": state.size,
        "steps": state.steps.trim().parse::<u64>().unwrap_or(8),
        "cfg_scale": state.cfg_scale.trim().parse::<f64>().unwrap_or(3.5),
    });
    if !state.checkpoint_path.trim().is_empty() {
        body["model"] = json!(state.checkpoint_path.trim());
    }
    // empty or 0 is off; the engine answers a number outside 0 to 1 with the reason
    if let Ok(threshold) = state.step_cache.trim().replace(',', ".").parse::<f64>() {
        if threshold != 0.0 {
            body["step_cache"] = json!(threshold);
        }
    }
    if let Ok(seed) = state.seed.trim().parse::<u64>() {
        body["seed"] = json!(seed);
    }
    if !state.text_encoder.trim().is_empty() {
        body["text_encoder"] = json!(state.text_encoder.trim());
    }
    if !state.text_encoder_2.trim().is_empty() {
        body["text_encoder_2"] = json!(state.text_encoder_2.trim());
    }
    if !state.vae.trim().is_empty() {
        body["vae"] = json!(state.vae.trim());
    }
    if !state.lora_path.trim().is_empty() {
        let strength = state.lora_strength.trim().parse::<f64>().unwrap_or(1.0);
        body["loras"] = json!([{ "path": state.lora_path.trim(), "strength": strength }]);
    }
    if state.tab == CreateTab::Video {
        body["num_frames"] = json!(state.frames.trim().parse::<u64>().unwrap_or(17));
        body["fps"] = json!(state.fps.trim().parse::<u64>().unwrap_or(16));
        body["guidance"] = json!(state.cfg_scale.trim().parse::<f64>().unwrap_or(5.0));
        let fmt = state.video_format.trim();
        body["response_format"] = json!(if fmt.is_empty() { "apng" } else { fmt });
        if !state.video_low_noise.trim().is_empty() {
            body["model_low_noise"] = json!(state.video_low_noise.trim());
        }
        if !state.video_quant.trim().is_empty() {
            body["quant"] = json!(state.video_quant.trim());
        }
        let img_path = state.video_start_image.trim();
        if !img_path.is_empty() {
            if let Ok(bytes) = std::fs::read(img_path) {
                let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                body["image"] = json!(b64);
            }
        }
    }
    body
}

fn poll_video_later(base: &str) -> Task<Message> {
    let base = base.to_owned();
    Task::perform(
        async move {
            tokio::time::sleep(std::time::Duration::from_millis(700)).await;
            fetch_video_status(base).await
        },
        |r| Message::Create(CreateMsg::VideoStatusLoaded(r)),
    )
}

/// Width of the video in the preview; its frames are kept in this size.
const PREVIEW_WIDTH: u32 = 440;

/// The frames of an animated PNG as RGBA, no wider than the preview. Empty for a PNG with one picture.
fn animation_frames(png: &[u8]) -> Vec<(u32, u32, Vec<u8>)> {
    use image::AnimationDecoder as _;
    let Ok(decoder) = image::codecs::png::PngDecoder::new(std::io::Cursor::new(png)) else { return Vec::new() };
    if !decoder.is_apng().unwrap_or(false) {
        return Vec::new();
    }
    let Ok(animation) = decoder.apng() else { return Vec::new() };
    animation
        .into_frames()
        .map_while(Result::ok)
        .map(|f| {
            let full = f.into_buffer();
            let (w, h) = full.dimensions();
            let small = if w > PREVIEW_WIDTH {
                image::imageops::resize(&full, PREVIEW_WIDTH, (h * PREVIEW_WIDTH / w).max(1), image::imageops::FilterType::Triangle)
            } else {
                full
            };
            (small.width(), small.height(), small.into_raw())
        })
        .collect()
}

async fn fetch_video_status(base: String) -> Result<(bool, String, usize, usize), String> {
    let v = crate::models::get_json(&base, "/api/studio/media/video/status").await?;
    Ok((
        v["running"].as_bool().unwrap_or(false),
        v["stage"].as_str().unwrap_or_default().to_owned(),
        v["step"].as_u64().unwrap_or(0) as usize,
        v["total_steps"].as_u64().unwrap_or(0) as usize,
    ))
}

async fn cancel_video_job(base: String) -> Result<bool, String> {
    let v = crate::models::post(&base, "/api/studio/media/video/cancel", json!({})).await?;
    Ok(v["cancelled"].as_bool().unwrap_or(false))
}

/// Relative server URL of the PNG thumbnail for a gallery item, if any.
pub fn thumb_path_for(item: &GalleryItem) -> Option<String> {
    if !item.preview_url.trim().is_empty() {
        return Some(item.preview_url.clone());
    }
    if item.kind == "image" && !item.url.trim().is_empty() {
        return Some(item.url.clone());
    }
    if item.kind == "image" && !item.file.trim().is_empty() {
        return Some(format!("/api/studio/media/file/{}", crate::modelpicker::urlencode(&item.file)));
    }
    None
}

fn downloads_dir() -> std::path::PathBuf {
    dirs::download_dir().or_else(dirs::home_dir).unwrap_or_else(|| std::path::PathBuf::from("."))
}

/// Writes `bytes` into `dir/name`, stripping any directory components from `name`.
pub fn save_media_bytes(dir: &std::path::Path, name: &str, bytes: &[u8]) -> Result<String, String> {
    let clean = std::path::Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty() && !s.contains(".."))
        .ok_or_else(|| crate::i18n::tr("invalid filename", &[]))?;
    std::fs::create_dir_all(dir).map_err(|e| crate::i18n::tr("cannot create folder {0}: {1}", &[dir.display().to_string(), e.to_string()]))?;
    let path = dir.join(clean);
    std::fs::write(&path, bytes).map_err(|e| crate::i18n::tr("cannot save {0}: {1}", &[path.display().to_string(), e.to_string()]))?;
    Ok(path.display().to_string())
}

async fn fetch_bytes(base: String, rel_path: String) -> Result<Vec<u8>, String> {
    let url = if rel_path.starts_with("http://") || rel_path.starts_with("https://") {
        rel_path
    } else {
        format!("{base}{rel_path}")
    };
    let resp = crate::api::server_request(&crate::api::plain_client(), reqwest::Method::GET, &base, &url)
        .send()
        .await
        .map_err(|e| crate::i18n::tr("no server at {0}: {1}", &[base.clone(), e.to_string()]))?;
    if !resp.status().is_success() {
        return Err(crate::i18n::tr("the server answered {0}", std::slice::from_ref(&resp.status().to_string())));
    }
    resp.bytes().await.map(|b| b.to_vec()).map_err(|e| e.to_string())
}

async fn download_media_to_disk(base: String, file: String) -> Result<String, String> {
    let bytes = fetch_bytes(base, format!("/api/studio/media/file/{}", crate::modelpicker::urlencode(&file))).await?;
    save_media_bytes(&downloads_dir(), &file, &bytes)
}

async fn run_generate(base: String, video: bool, body: Value) -> Result<GeneratedMedia, String> {
    let endpoint = if video { "/v1/videos/generations" } else { "/v1/images/generations" };
    let v = crate::models::post(&base, endpoint, body).await?;
    let first = v
        .pointer("/data/0")
        .ok_or_else(|| crate::i18n::tr("server returned no generated media", &[]))?;
    let url_str = first.get("url").and_then(Value::as_str).map(str::to_owned);
    let container = first.get("container").and_then(Value::as_str).unwrap_or_default();
    let png_bytes = if video {
        if container == "apng" {
            if let Some(ref u) = url_str {
                fetch_bytes(base.clone(), u.clone()).await.map_err(|e| crate::i18n::tr("the video is finished, but could not be fetched: {0}", std::slice::from_ref(&e.to_string())))?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        }
    } else {
        let b64 = first
            .get("b64_json")
            .and_then(Value::as_str)
            .ok_or_else(|| crate::i18n::tr("missing PNG preview bytes from server", &[]))?;
        base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| crate::i18n::tr("base64 decode error: {0}", std::slice::from_ref(&e.to_string())))?
    };
    let (png_bytes, frames) = if video && !png_bytes.is_empty() {
        tokio::task::spawn_blocking(move || {
            let frames = animation_frames(&png_bytes);
            (png_bytes, frames)
        })
        .await
        .map_err(|e| e.to_string())?
    } else {
        (png_bytes, Vec::new())
    };
    let family = first.get("family").and_then(Value::as_str).unwrap_or("unknown");
    let source = first.get("weight_source").and_then(Value::as_str).unwrap_or("unknown");
    let quant = first.get("weight_quant").and_then(Value::as_str).unwrap_or("f32");
    let dev = first.get("device").and_then(Value::as_str).unwrap_or("cpu");
    let fallbacks = first
        .get("cpu_fallbacks")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    let fb_note = if fallbacks.is_empty() {
        String::new()
    } else {
        crate::i18n::tr(" · cpu_fallbacks=[{0}]", std::slice::from_ref(&fallbacks))
    };
    let reused = first.get("steps_reused").and_then(Value::as_u64).unwrap_or(0);
    let fb_note = if reused > 0 { format!("{fb_note}{}", crate::i18n::tr(" · {0} passes from the step cache", std::slice::from_ref(&crate::app::group(reused)))) } else { fb_note };
    let ms = first
        .get("elapsed_ms")
        .and_then(Value::as_u64)
        .or_else(|| first.pointer("/stage_ms/total_ms").and_then(Value::as_f64).map(|x| x.round() as u64))
        .unwrap_or(0);
    let seed = first.get("seed").and_then(Value::as_u64).unwrap_or(0);
    let file = url_str
        .as_deref()
        .and_then(|u| u.rsplit('/').next())
        .map(str::to_owned);
    let files_used = first
        .get("files_used")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    let files_note = if files_used.is_empty() {
        String::new()
    } else {
        crate::i18n::tr(" · files=[{0}]", std::slice::from_ref(&files_used))
    };
    let summary = if video {
        let nf = first.get("num_frames").and_then(Value::as_u64).unwrap_or(0);
        let fps = first.get("fps").and_then(Value::as_u64).unwrap_or(0);
        crate::i18n::tr("Video · {0} ({1}, {2}) · {3}f @ {4}fps · {5}{6} · seed {7} · {8} ms", &[family.to_string(), container.to_string(), quant.to_string(), crate::app::group(nf), crate::app::group(fps), dev.to_string(), fb_note.clone(), crate::app::group(seed), crate::app::group(ms)])
    } else {
        crate::i18n::tr("Image · {0} ({1}, {2}) · {3}{4} · seed {5} · {6} ms{7}", &[family.to_string(), source.to_string(), quant.to_string(), dev.to_string(), fb_note.clone(), crate::app::group(seed), crate::app::group(ms), files_note.clone()])
    };
    Ok(GeneratedMedia {
        kind: if video { "video".into() } else { "image".into() },
        png_bytes,
        frames,
        fps: first.get("fps").and_then(Value::as_u64).map_or(16, |f| f.clamp(1, 60) as u32),
        file,
        summary,
        gif_url: url_str,
        avi_url: first.get("avi_url").and_then(Value::as_str).map(str::to_owned),
    })
}

async fn fetch_gallery(base: String) -> Result<Vec<GalleryItem>, String> {
    let v = crate::models::get_json(&base, "/api/studio/media").await?;
    let items = v
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|it| GalleryItem {
            id: it["id"].as_str().unwrap_or_default().to_owned(),
            file: it["file"].as_str().unwrap_or_default().to_owned(),
            kind: it["kind"].as_str().unwrap_or("image").to_owned(),
            prompt: it["prompt"].as_str().unwrap_or_default().to_owned(),
            size: format!("{}x{}", it["width"].as_u64().unwrap_or(0), it["height"].as_u64().unwrap_or(0)),
            family: it["family"].as_str().unwrap_or_default().to_owned(),
            url: it["url"].as_str().unwrap_or_default().to_owned(),
            preview_url: it["preview_url"].as_str().unwrap_or_default().to_owned(),
            avi_url: it["avi_url"].as_str().unwrap_or_default().to_owned(),
        })
        .collect();
    Ok(items)
}

async fn delete_gallery_item(base: String, file: String) -> Result<Vec<GalleryItem>, String> {
    let client = crate::api::plain_client();
    let url = format!("{base}/api/studio/media/file/{}", crate::modelpicker::urlencode(&file));
    let resp = crate::api::server_request(&client, reqwest::Method::DELETE, &base, &url).send().await.map_err(|e| crate::i18n::tr("no server at {0}: {1}", &[base.clone(), e.to_string()]))?;
    let status = resp.status();
    if !status.is_success() {
        let data: Value = resp.json().await.unwrap_or(Value::Null);
        let msg = data.pointer("/error/message").and_then(Value::as_str).or_else(|| data.get("error").and_then(Value::as_str));
        return Err(msg.map(str::to_string).unwrap_or_else(|| crate::i18n::tr("the server answered {0}", std::slice::from_ref(&status.to_string()))));
    }
    fetch_gallery(base).await
}

/// Parses `GET /api/studio/providers/models` into selectable Arena entries.
pub fn parse_provider_models(v: &Value) -> Vec<ArenaProviderModel> {
    v.get("models")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| {
                    let provider = m.get("provider").and_then(Value::as_str)?.trim();
                    let id = m.get("id").and_then(Value::as_str)?.trim();
                    if provider.is_empty() || id.is_empty() {
                        return None;
                    }
                    let provider_name = m
                        .get("provider_name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(provider);
                    Some(ArenaProviderModel {
                        provider: provider.to_owned(),
                        provider_name: provider_name.to_owned(),
                        id: id.to_owned(),
                        spec: format!("provider:{provider}:{id}"),
                        label: format!("{provider_name} · {id}"),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Resolves an Arena model specifier into `(endpoint_path, request_body)`.
/// Values starting with `provider:<provider_id>:<model_id>` route through `/api/studio/providers/chat`;
/// everything else goes to the local `/v1/chat/completions` server.
pub fn arena_request_spec(model: &str, temp: f64, prompt: &str) -> (&'static str, Value) {
    let trimmed = model.trim();
    let mut inner = json!({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "max_tokens": 512,
        "stream": false
    });
    if let Some(rest) = trimmed.strip_prefix("provider:") {
        if let Some((provider_id, model_id)) = rest.split_once(':') {
            if !provider_id.is_empty() && !model_id.is_empty() {
                inner["model"] = json!(model_id);
                return (
                    "/api/studio/providers/chat",
                    json!({ "provider": provider_id, "request": inner }),
                );
            }
        }
    }
    if !trimmed.is_empty() && trimmed != "default" {
        inner["model"] = json!(trimmed);
    }
    ("/v1/chat/completions", inner)
}

async fn fetch_provider_models(base: String) -> Result<Vec<ArenaProviderModel>, String> {
    let v = crate::models::get_json(&base, "/api/studio/providers/models").await?;
    Ok(parse_provider_models(&v))
}

async fn call_arena_one(base: String, label: String, model: String, temp: f64, prompt: String) -> Result<ArenaSide, String> {
    let started = std::time::Instant::now();
    let (endpoint, body) = arena_request_spec(&model, temp, &prompt);
    let resp = crate::models::post(&base, endpoint, body).await?;
    let text = resp
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let tokens = resp.pointer("/usage/completion_tokens").and_then(Value::as_u64).unwrap_or(0);
    let elapsed_ms = started.elapsed().as_millis().max(1) as u64;
    let tok_s = (tokens as f64) / ((elapsed_ms as f64) / 1000.0);
    Ok(ArenaSide { label, text, elapsed_ms, tokens, tok_s })
}

async fn run_arena(
    base: String,
    prompt: String,
    ma: String,
    ta: f64,
    mb: String,
    tb: f64,
) -> Result<(ArenaSide, ArenaSide), String> {
    let (ra, rb) = tokio::join!(
        call_arena_one(base.clone(), crate::i18n::tr("Side A ({0}, T={1})", &[ma.clone(), crate::i18n::format_fixed(crate::i18n::current(), ta, 2)]), ma, ta, prompt.clone()),
        call_arena_one(base, crate::i18n::tr("Side B ({0}, T={1})", &[mb.clone(), crate::i18n::format_fixed(crate::i18n::current(), tb, 2)]), mb, tb, prompt),
    );
    Ok((ra?, rb?))
}

/// Formats a human-readable summary of `/api/studio/extract`.
pub fn format_extract_status(name: &str, v: &Value) -> String {
    let pages = v.get("pages").and_then(Value::as_u64);
    let truncated = v.get("truncated").and_then(Value::as_bool).unwrap_or(false);
    let chars = v.get("text").and_then(Value::as_str).map(|s| s.len()).unwrap_or(0);
    let mut parts = vec![crate::i18n::tr("Extracted {0} chars from {1}", &[crate::app::group(chars as u64), name.to_string()])];
    if let Some(p) = pages {
        parts.push(crate::i18n::tr("{0} page(s)", std::slice::from_ref(&crate::app::group(p))));
    }
    if truncated {
        parts.push(crate::i18n::tr("truncated to server limit", &[]));
    }
    parts.join(" · ")
}

async fn extract_recipe_file(base: String, path: String) -> Result<(String, String), String> {
    let bytes = std::fs::read(&path).map_err(|e| crate::i18n::tr("cannot read {0}: {1}", &[path.clone(), e.to_string()]))?;
    let name = std::path::Path::new(&path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("document.txt")
        .to_owned();
    let url = format!("{base}/api/studio/extract?name={}", crate::modelpicker::urlencode(&name));
    let resp = crate::api::server_request(&crate::api::plain_client(), reqwest::Method::POST, &base, &url)
        .body(bytes)
        .send()
        .await
        .map_err(|e| crate::i18n::tr("no server at {0}: {1}", &[base.clone(), e.to_string()]))?;
    let status = resp.status();
    let data: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        let msg = data
            .pointer("/error/message")
            .and_then(Value::as_str)
            .or_else(|| data.get("error").and_then(Value::as_str));
        return Err(msg.map(str::to_string).unwrap_or_else(|| crate::i18n::tr("extract failed ({0})", std::slice::from_ref(&status.to_string()))));
    }
    let text = data.get("text").and_then(Value::as_str).unwrap_or_default().to_owned();
    if text.trim().is_empty() {
        return Err(crate::i18n::tr("no text could be extracted from {0}", std::slice::from_ref(&name)));
    }
    Ok((text, format_extract_status(&name, &data)))
}

async fn run_recipe(base: String, body: Value) -> Result<RecipeOutput, String> {
    let v = crate::models::post(&base, "/api/studio/tune/recipe", body).await?;
    Ok(RecipeOutput {
        examples: v["examples"].as_u64().unwrap_or(0),
        format: v["format"].as_str().unwrap_or("chatml").to_owned(),
        saved_path: v["saved_path"].as_str().map(str::to_owned),
        preview: v["jsonl"].as_str().unwrap_or_default().lines().take(6).collect::<Vec<_>>().join("\n"),
    })
}

async fn fetch_datasets(base: String) -> Result<Vec<DatasetItem>, String> {
    let v = crate::models::get_json(&base, "/api/studio/tune/datasets").await?;
    let items = v
        .get("datasets")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|d| DatasetItem {
            name: d["name"].as_str().unwrap_or_default().to_owned(),
            bytes: d["bytes"].as_u64().unwrap_or(0),
            examples: d["examples"].as_u64().unwrap_or(0),
        })
        .collect();
    Ok(items)
}

async fn load_dataset_text(base: String, name: String) -> Result<String, String> {
    let url = format!("{base}/api/studio/tune/datasets/{}", crate::modelpicker::urlencode(&name));
    let resp = crate::api::server_request(&crate::api::plain_client(), reqwest::Method::GET, &base, &url).send().await.map_err(|e| crate::i18n::tr("no server at {0}: {1}", &[base.clone(), e.to_string()]))?;
    if !resp.status().is_success() {
        return Err(crate::i18n::tr("the server answered {0}", std::slice::from_ref(&resp.status().to_string())));
    }
    resp.text().await.map_err(|e| e.to_string())
}

async fn delete_dataset_item(base: String, name: String) -> Result<Vec<DatasetItem>, String> {
    let url = format!("{base}/api/studio/tune/datasets/{}", crate::modelpicker::urlencode(&name));
    let resp = crate::api::server_request(&crate::api::plain_client(), reqwest::Method::DELETE, &base, &url).send().await.map_err(|e| crate::i18n::tr("no server at {0}: {1}", &[base.clone(), e.to_string()]))?;
    if !resp.status().is_success() {
        return Err(crate::i18n::tr("the server answered {0}", std::slice::from_ref(&resp.status().to_string())));
    }
    fetch_datasets(base).await
}


fn recipe_blocks_card<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let mut col = column![
        text(crate::i18n::tr("Recipe blocks (check, test run, full run)", &[])).size(13).color(t.fg_soft),
        input_field(t, crate::i18n::tr("Recipe JSON", &[]), &state.recipe_json, CreateMsg::RecipeJson),
    ]
    .spacing(8);
    if let Some(check_text) = &state.recipe_check_text {
        col = col.push(text(check_text.as_str()).size(12).color(t.muted));
    }
    let chain: Element<'_, Message> = if state.recipe_chain.is_empty() {
        text(crate::i18n::tr("Check the recipe to see its blocks in order.", &[])).size(12).color(t.muted).into()
    } else {
        state.recipe_chain.iter().fold(column![].spacing(4), |col, b| {
            let id = b["id"].as_str().unwrap_or_default().to_owned();
            let label = b["label"].as_str().filter(|s| !s.is_empty()).unwrap_or(&id).to_owned();
            let kind = b["kind"].as_str().unwrap_or_default().to_owned();
            let sample = state.recipe_samples.iter().find(|(bid, _)| *bid == id).map(|(_, s)| s.clone()).unwrap_or_default();
            col.push(row![
                text(crate::i18n::tr("{0} ({1})", &[label, kind])).size(12).color(t.fg_soft).width(Length::Fill),
                text(sample).size(11).color(t.muted),
            ].spacing(8))
        }).into()
    };
    col = col.push(chain);
    col = col.push(row![
        button(text(crate::i18n::tr("Check recipe", &[])).size(12).color(t.fg_soft)).on_press(Message::Create(CreateMsg::RecipeCheck)).padding([6, 12]).style(theme::secondary_button(t)),
        button(text(crate::i18n::tr("Test run (few rows)", &[])).size(12).color(t.fg_soft)).on_press(Message::Create(CreateMsg::RecipeTestRun)).padding([6, 12]).style(theme::secondary_button(t)),
        button(text(crate::i18n::tr("Run recipe", &[])).size(12).color(t.on_primary)).on_press(Message::Create(CreateMsg::RecipeRunJob)).padding([6, 12]).style(theme::primary_button(t)),
        button(text(crate::i18n::tr("Cancel run", &[])).size(12).color(t.fg_soft)).on_press_maybe(state.recipe_job_running.then_some(Message::Create(CreateMsg::RecipeCancelJob))).padding([6, 12]).style(theme::secondary_button(t)),
        button(text(crate::i18n::tr("Resume run", &[])).size(12).color(t.fg_soft)).on_press(Message::Create(CreateMsg::RecipeResumeJob)).padding([6, 12]).style(theme::secondary_button(t)),
    ].spacing(8));
    if let Some(job_text) = &state.recipe_job_text {
        col = col.push(text(job_text.as_str()).size(12).color(t.muted));
    }
    col = col.push(text(crate::i18n::tr("Dataset view", &[])).size(13).color(t.fg_soft));
    col = col.push(row![
        input_field(t, crate::i18n::tr("Dataset name", &[]), &state.dataset_name, CreateMsg::RecipeDatasetName),
        input_field(t, crate::i18n::tr("Search rows", &[]), &state.dataset_search, CreateMsg::RecipeSearch),
        button(text(crate::i18n::tr("Previous page", &[])).size(12).color(t.fg_soft)).on_press(Message::Create(CreateMsg::RecipePrevPage)).padding([6, 10]).style(theme::secondary_button(t)),
        button(text(crate::i18n::tr("Next page", &[])).size(12).color(t.fg_soft)).on_press(Message::Create(CreateMsg::RecipeNextPage)).padding([6, 10]).style(theme::secondary_button(t)),
        button(text(crate::i18n::tr("Statistics", &[])).size(12).color(t.fg_soft)).on_press(Message::Create(CreateMsg::RecipeStats)).padding([6, 10]).style(theme::secondary_button(t)),
    ].spacing(8));
    if let Some(meta) = &state.dataset_meta {
        col = col.push(text(meta.as_str()).size(12).color(t.muted));
    }
    if let Some(rows) = &state.dataset_rows_text {
        col = col.push(text(rows.as_str()).size(11).color(t.fg_soft));
    }
    col = col.push(row![
        input_field(t, crate::i18n::tr("Row line", &[]), &state.recipe_line_text, CreateMsg::RecipeLine),
        input_field(t, crate::i18n::tr("Edit row (JSON)", &[]), &state.recipe_edit_text, CreateMsg::RecipeEditText),
        button(text(crate::i18n::tr("Edit row", &[])).size(12).color(t.fg_soft)).on_press(Message::Create(CreateMsg::RecipeEditRow(state.recipe_line_text.clone()))).padding([6, 10]).style(theme::secondary_button(t)),
        button(text(crate::i18n::tr("Delete row", &[])).size(12).color(t.danger)).on_press(Message::Create(CreateMsg::RecipeDeleteRow(state.recipe_line_text.clone()))).padding([6, 10]).style(theme::secondary_button(t)),
        input_field(t, crate::i18n::tr("Hub dataset (owner/name)", &[]), &state.recipe_hub_dataset, CreateMsg::RecipeHubDataset),
        button(text(crate::i18n::tr("Upload to Hub", &[])).size(12).color(t.fg_soft)).on_press(Message::Create(CreateMsg::RecipeUpload)).padding([6, 12]).style(theme::secondary_button(t)),
    ].spacing(8));
    card(t, "Recipe blocks", col.into())
}

pub fn page<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let tab_btn = |label: String, tab: CreateTab| {
        let active = state.tab == tab;
        button(text(label).size(13).color(if active { t.on_primary } else { t.fg_soft }))
            .on_press(Message::Create(CreateMsg::Tab(tab)))
            .padding([6, 14])
            .style(move |th, st| {
                if active {
                    theme::primary_button(t)(th, st)
                } else {
                    theme::secondary_button(t)(th, st)
                }
            })
    };

    let tabs = row![
        tab_btn(crate::i18n::tr("Image Studio", &[]), CreateTab::Image),
        tab_btn(crate::i18n::tr("Video Studio", &[]), CreateTab::Video),
        tab_btn(crate::i18n::tr("Model Arena", &[]), CreateTab::Arena),
        tab_btn(crate::i18n::tr("Data Recipes", &[]), CreateTab::Recipes),
    ]
    .spacing(8);

    let err_banner: Element<'_, Message> = if let Some(err) = &state.error {
        container(text(err.as_str()).size(13).color(t.danger))
            .padding([8, 12])
            .style(theme::card(t, theme::R_SM, false))
            .into()
    } else {
        Space::new().height(0).into()
    };

    let body: Element<'_, Message> = match state.tab {
        CreateTab::Image | CreateTab::Video => media_view(state, t),
        CreateTab::Arena => arena_view(state, t),
        CreateTab::Recipes => recipe_view(state, t),
    };

    scrollable(
        column![
            row![
                text(crate::i18n::tr("Studio Create & Workbench", &[])).size(22).font(Font { weight: iced::font::Weight::Semibold, ..Font::DEFAULT }).color(t.fg),
                Space::new().width(Length::Fill),
                text(crate::i18n::tr("100% Pure Rust · Zero Python", &[])).size(12).color(t.muted),
            ]
            .align_y(Alignment::Center),
            tabs,
            err_banner,
            body,
        ]
        .spacing(16)
        .padding(24)
        .max_width(1040),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

fn input_field<'a>(
    _t: Tokens,
    placeholder: impl std::borrow::Borrow<str>,
    val: &'a str,
    on_change: impl Fn(String) -> CreateMsg + 'a,
) -> Element<'a, Message> {
    text_input(placeholder.borrow(), val)
        .on_input(move |s| Message::Create(on_change(s)))
        .size(14)
        .padding([8, 10])
        .into()
}

fn media_view<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let is_video = state.tab == CreateTab::Video;
    if is_video {
        let preset_btn = |label: String, preset: &'static str| {
            button(text(label).size(12).color(t.fg_soft))
                .on_press(Message::Create(CreateMsg::ApplyMediaPreset(preset)))
                .padding([4, 10])
                .style(theme::secondary_button(t))
        };
        let presets = row![
            preset_btn(crate::i18n::tr("Fast 512×512 · 9f", &[]), "wan_fast"),
            preset_btn(crate::i18n::tr("Standard 832×480 · 17f", &[]), "wan_832x480"),
            preset_btn(crate::i18n::tr("HD 1280×704 · 33f", &[]), "wan_1280x704"),
        ]
        .spacing(6);
        let ph_prompt = crate::i18n::tr("Describe the video scene and motion…", &[]);
        let ph_neg = crate::i18n::tr("Negative prompt (optional)", &[]);
        let ph_seed = crate::i18n::tr("random", &[]);
        let ph_second = crate::i18n::tr("Second file (Wan2.2 A14B low noise, optional)", &[]);
        let ph_start = crate::i18n::tr("Optional start image path (PNG/JPEG/WebP for Wan2.2-TI2V I2V)", &[]);
        let mut controls = column![
            text(crate::i18n::tr("Prompt", &[])).size(12).color(t.muted),
            input_field(t, ph_prompt, &state.prompt, CreateMsg::Prompt),
            presets,
            text(crate::i18n::tr("Negative Prompt & Wan Checkpoint (local dir, HF repo id, or owner/repo:file.gguf)", &[])).size(12).color(t.muted),
            row![
                input_field(t, ph_neg, &state.negative_prompt, CreateMsg::NegativePrompt),
                input_field(t, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", &state.checkpoint_path, CreateMsg::CheckpointPath),
                button(text(crate::i18n::tr("Browse…", &[])).size(12).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::PickCheckpoint))
                    .padding([8, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
            row![
                column![text(crate::i18n::tr("Size", &[])).size(11).color(t.muted), input_field(t, "832x480", &state.size, CreateMsg::Size)].spacing(4).width(Length::Fill),
                column![text(crate::i18n::tr("Frames", &[])).size(11).color(t.muted), input_field(t, "17", &state.frames, CreateMsg::Frames)].spacing(4).width(74),
                column![text(crate::i18n::tr("FPS", &[])).size(11).color(t.muted), input_field(t, "16", &state.fps, CreateMsg::Fps)].spacing(4).width(64),
                column![text(crate::i18n::tr("Steps", &[])).size(11).color(t.muted), input_field(t, "20", &state.steps, CreateMsg::Steps)].spacing(4).width(68),
                column![text(crate::i18n::tr("Guidance", &[])).size(11).color(t.muted), input_field(t, "5.0", &state.cfg_scale, CreateMsg::Cfg)].spacing(4).width(74),
                column![text(crate::i18n::tr("Seed", &[])).size(11).color(t.muted), input_field(t, ph_seed, &state.seed, CreateMsg::Seed)].spacing(4).width(100),
            ]
            .spacing(10),
            row![
                column![text(crate::i18n::tr("Quant (auto/q4_k/q8_0/bf16/f32)", &[])).size(11).color(t.muted), input_field(t, "auto", &state.video_quant, CreateMsg::VideoQuant)].spacing(4).width(Length::Fill),
                column![text(crate::i18n::tr("Format (apng / avi)", &[])).size(11).color(t.muted), input_field(t, "apng", &state.video_format, CreateMsg::VideoFormat)].spacing(4).width(120),
                column![text(crate::i18n::tr("Step cache", &[])).size(11).color(t.muted), input_field(t, "off", &state.step_cache, CreateMsg::StepCache)].spacing(4).width(96),
            ]
            .spacing(10),
            row![
                input_field(t, ph_second, &state.video_low_noise, CreateMsg::VideoLowNoise),
                input_field(t, ph_start, &state.video_start_image, CreateMsg::VideoStartImage),
                button(text(crate::i18n::tr("Pick Image…", &[])).size(12).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::PickVideoStartImage))
                    .padding([8, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        ]
        .spacing(10);

        let go_btn = button(text(crate::i18n::tr(if state.busy { "Generating Video…" } else { "Generate Video" }, &[])).size(14).color(t.on_primary))
            .on_press_maybe((!state.busy).then_some(Message::Create(CreateMsg::Generate)))
            .padding([10, 18])
            .style(theme::primary_button(t));
        let mut actions = row![go_btn].spacing(10).align_y(Alignment::Center);
        if state.busy {
            actions = actions.push(
                button(text(crate::i18n::tr("Cancel", &[])).size(13).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::CancelVideo))
                    .padding([10, 14])
                    .style(theme::secondary_button(t)),
            );
        }
        if let Some(prog) = &state.video_progress {
            actions = actions.push(text(prog.as_str()).size(12).color(t.muted));
        }
        controls = controls.push(actions);
        if let Some(status) = &state.media_status {
            controls = controls.push(text(status.as_str()).size(12).color(t.ok));
        }

        let form_card = card(
            t,
            "Pure-Rust Video Generation (Wan2.1 / Wan2.2 / A14B)",
            controls.into(),
        );

        let preview_card: Element<'_, Message> = if let Some(handle) = &state.preview {
            let info = state.preview_info.as_deref().unwrap_or("Generated APNG preview");
            card(
                t,
                "Generated Video",
                column![
                    img_widget(handle.clone()).width(Length::Fixed(440.0)),
                    row![
                        text(crate::i18n::tr(info, &[])).size(12).color(t.muted).width(Length::Fill),
                        button(text(crate::i18n::tr("Save / Export", &[])).size(12).color(t.fg_soft))
                            .on_press(Message::Create(CreateMsg::ExportPreview))
                            .padding([6, 12])
                            .style(theme::secondary_button(t)),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                ]
                .spacing(10)
                .into(),
            )
        } else if let Some(info) = &state.preview_info {
            let mut c = column![text(info.as_str()).size(12).color(t.muted)].spacing(8);
            if let Some(file) = &state.preview_file {
                c = c.push(
                    button(text(crate::i18n::tr("Download {0}", std::slice::from_ref(file))).size(12).color(t.fg_soft))
                        .on_press(Message::Create(CreateMsg::ExportMedia(file.clone())))
                        .padding([6, 12])
                        .style(theme::secondary_button(t)),
                );
            }
            card(t, "Generated Video", c.into())
        } else {
            Space::new().height(0).into()
        };

        return column![form_card, preview_card].spacing(14).into();
    }
    let preset_btn = |label: String, preset: &'static str| {
        button(text(label).size(12).color(t.fg_soft))
            .on_press(Message::Create(CreateMsg::ApplyMediaPreset(preset)))
            .padding([4, 10])
            .style(theme::secondary_button(t))
    };
    let presets = row![
        preset_btn(crate::i18n::tr("512×512 Fast", &[]), "square_512"),
        preset_btn(crate::i18n::tr("Portrait 512×768", &[]), "portrait"),
        preset_btn(crate::i18n::tr("HD 1024×1024", &[]), "hd_1024"),
        preset_btn(crate::i18n::tr("Quality 20 steps", &[]), "quality"),
    ]
    .spacing(6);
    let ph_prompt = crate::i18n::tr("Describe what to generate…", &[]);
    let ph_neg = crate::i18n::tr("Negative prompt (optional; ignored at CFG 0)", &[]);
    let ph_ckpt = crate::i18n::tr("Diffusers directory or Tongyi-MAI/Z-Image-Turbo", &[]);
    let ph_seed = crate::i18n::tr("random", &[]);
    let ph_te = crate::i18n::tr("text_encoder (Qwen3-4B / clip_l)", &[]);
    let ph_te2 = crate::i18n::tr("text_encoder_2 (T5-XXL for FLUX)", &[]);
    let ph_vae = crate::i18n::tr("vae (ae.safetensors)", &[]);
    let ph_lora = crate::i18n::tr("LoRA .safetensors (diffusers / ComfyUI / kohya)", &[]);
    let mut controls = column![
        text(crate::i18n::tr("Prompt", &[])).size(12).color(t.muted),
        input_field(t, ph_prompt, &state.prompt, CreateMsg::Prompt),
        presets,
        text(crate::i18n::tr("Negative Prompt & Diffusers Checkpoint (required local directory or HF repo id, e.g. Tongyi-MAI/Z-Image-Turbo)", &[])).size(12).color(t.muted),
        row![
            input_field(t, ph_neg, &state.negative_prompt, CreateMsg::NegativePrompt),
            input_field(t, ph_ckpt, &state.checkpoint_path, CreateMsg::CheckpointPath),
            button(text(crate::i18n::tr("Browse…", &[])).size(12).color(t.fg_soft))
                .on_press(Message::Create(CreateMsg::PickCheckpoint))
                .padding([8, 12])
                .style(theme::secondary_button(t)),
        ]
        .spacing(10)
        .align_y(Alignment::Center),
        row![
            column![text(crate::i18n::tr("Size", &[])).size(11).color(t.muted), input_field(t, "1024x1024", &state.size, CreateMsg::Size)].spacing(4).width(Length::Fill),
            column![text(crate::i18n::tr("Steps", &[])).size(11).color(t.muted), input_field(t, "8", &state.steps, CreateMsg::Steps)].spacing(4).width(80),
            column![text("CFG").size(11).color(t.muted), input_field(t, "0.0", &state.cfg_scale, CreateMsg::Cfg)].spacing(4).width(80),
            column![text(crate::i18n::tr("Step cache", &[])).size(11).color(t.muted), input_field(t, "off", &state.step_cache, CreateMsg::StepCache)].spacing(4).width(80),
            column![text(crate::i18n::tr("Seed", &[])).size(11).color(t.muted), input_field(t, ph_seed, &state.seed, CreateMsg::Seed)].spacing(4).width(120),
        ]
        .spacing(10),
        text(crate::i18n::tr("Optional Component Overrides & LoRA (leave blank for ungated defaults)", &[])).size(11).color(t.muted),
        row![
            input_field(t, ph_te, &state.text_encoder, CreateMsg::TextEncoder),
            input_field(t, ph_te2, &state.text_encoder_2, CreateMsg::TextEncoder2),
            input_field(t, ph_vae, &state.vae, CreateMsg::Vae),
        ]
        .spacing(10),
        row![
            input_field(t, ph_lora, &state.lora_path, CreateMsg::LoraPath),
            input_field(t, "1.0", &state.lora_strength, CreateMsg::LoraStrength),
        ]
        .spacing(10),
    ]
    .spacing(10);

    let action_label = if state.busy {
        crate::i18n::tr("Generating in Pure Rust…", &[])
    } else {
        crate::i18n::tr("Generate Image (PNG)", &[])
    };
    let go_btn = button(text(action_label).size(14).color(t.on_primary))
        .on_press_maybe((!state.busy).then_some(Message::Create(CreateMsg::Generate)))
        .padding([10, 18])
        .style(theme::primary_button(t));
    controls = controls.push(go_btn);
    if let Some(status) = &state.media_status {
        controls = controls.push(text(status.as_str()).size(12).color(t.ok));
    }

    let form_card = card(
        t,
        "Pure-Rust Image Generation (Diffusers Checkpoint Required)",
        controls.into(),
    );

    let preview_card: Element<'_, Message> = if let Some(handle) = &state.preview {
        let mut inner = column![
            img_widget(handle.clone()).width(Length::Fixed(440.0)),
        ]
        .spacing(8);
        if let Some(info) = &state.preview_info {
            inner = inner.push(text(info.as_str()).size(12).color(t.muted));
        }
        if state.preview_bytes.is_some() {
            inner = inner.push(
                button(text(crate::i18n::tr("Save PNG to Downloads", &[])).size(12).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::ExportPreview))
                    .padding([6, 12])
                    .style(theme::secondary_button(t)),
            );
        }
        card(t, "Preview", inner.into())
    } else {
        card(
            t,
            "Preview",
            text(crate::i18n::tr("Generated image or video keyframe preview appears here. Works standalone or with local GGUF/Safetensors DiT checkpoints (Z-Image, FLUX, Qwen-Image, LTX-2.5, Wan2).", &[]))
                .size(13)
                .color(t.muted)
                .into(),
        )
    };

    let gallery_rows: Element<'_, Message> = if state.gallery.is_empty() {
        text(crate::i18n::tr("No generated images or videos yet.", &[])).size(12).color(t.muted).into()
    } else {
        state
            .gallery
            .iter()
            .take(6)
            .fold(column![].spacing(8), |col, g| {
                let thumb: Element<'_, Message> = if let Some(handle) = state.gallery_thumbs.get(&g.file) {
                    img_widget(handle.clone()).width(Length::Fixed(64.0)).height(Length::Fixed(64.0)).into()
                } else {
                    container(text(if g.kind == "video" { "VID" } else { "IMG" }).size(10).color(t.muted))
                        .center_x(Length::Fixed(64.0))
                        .center_y(Length::Fixed(64.0))
                        .style(theme::inset(t))
                        .into()
                };
                let mut btns = row![].spacing(6).align_y(Alignment::Center);
                if !g.file.is_empty() {
                    btns = btns.push(
                        button(text(crate::i18n::tr("Save", &[])).size(11).color(t.fg_soft))
                            .on_press(Message::Create(CreateMsg::ExportMedia(g.file.clone())))
                            .padding([4, 8])
                            .style(theme::secondary_button(t)),
                    );
                }
                if !g.avi_url.is_empty() {
                    if let Some(avi_file) = g.avi_url.rsplit('/').next().filter(|s| !s.is_empty()) {
                        btns = btns.push(
                            button(text(crate::i18n::tr("Save AVI", &[])).size(11).color(t.fg_soft))
                                .on_press(Message::Create(CreateMsg::ExportMedia(avi_file.to_owned())))
                                .padding([4, 8])
                                .style(theme::secondary_button(t)),
                        );
                    }
                }
                btns = btns.push(
                    button(text(crate::i18n::tr("Delete", &[])).size(11).color(t.danger))
                        .on_press(Message::Create(CreateMsg::DeleteMedia(g.file.clone())))
                        .padding([4, 8])
                        .style(theme::secondary_button(t)),
                );
                col.push(
                    row![
                        thumb,
                        column![
                            text(format!("[{}] {} ({})", g.kind, g.size, g.family)).size(12).color(t.fg),
                            text(g.prompt.as_str()).size(11).color(t.muted),
                        ]
                        .spacing(2)
                        .width(Length::Fill),
                        btns,
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
            })
            .into()
    };

    column![
        form_card,
        preview_card,
        card(t, "Recent Creations", gallery_rows),
    ]
    .spacing(14)
    .into()
}

fn arena_view<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let mut provider_rows = column![].spacing(6);
    if let Some(note) = &state.arena_models_note {
        provider_rows = provider_rows.push(text(note.as_str()).size(11).color(t.muted));
    }
    if !state.arena_providers.is_empty() {
        let mut chips = row![].spacing(6);
        for pm in state.arena_providers.iter().take(6) {
            chips = chips.push(
                container(
                    row![
                        text(pm.label.as_str()).size(11).color(t.fg_soft),
                        button(text("A").size(10).color(t.primary))
                            .on_press(Message::Create(CreateMsg::ArenaModelA(pm.spec.clone())))
                            .padding([2, 6])
                            .style(theme::secondary_button(t)),
                        button(text("B").size(10).color(t.primary))
                            .on_press(Message::Create(CreateMsg::ArenaModelB(pm.spec.clone())))
                            .padding([2, 6])
                            .style(theme::secondary_button(t)),
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                )
                .padding([3, 6])
                .style(theme::inset(t)),
            );
        }
        provider_rows = provider_rows.push(chips.wrap());
    }

    let setup = card(
        t,
        "Side-by-Side Model & Sampling Arena",
        column![
            input_field(t, crate::i18n::tr("Enter prompt to race Side A vs Side B…", &[]), &state.arena_prompt, CreateMsg::ArenaPrompt),
            row![
                column![
                    text(crate::i18n::tr("Side A Model ('default', local id, or provider:id:model)", &[])).size(11).color(t.muted),
                    input_field(t, "default", &state.arena_model_a, CreateMsg::ArenaModelA),
                    text(crate::i18n::tr("Temp A", &[])).size(11).color(t.muted),
                    input_field(t, "0.2", &state.arena_temp_a, CreateMsg::ArenaTempA),
                ]
                .spacing(6)
                .width(Length::Fill),
                column![
                    text(crate::i18n::tr("Side B Model ('default', local id, or provider:id:model)", &[])).size(11).color(t.muted),
                    input_field(t, "default", &state.arena_model_b, CreateMsg::ArenaModelB),
                    text(crate::i18n::tr("Temp B", &[])).size(11).color(t.muted),
                    input_field(t, "0.9", &state.arena_temp_b, CreateMsg::ArenaTempB),
                ]
                .spacing(6)
                .width(Length::Fill),
            ]
            .spacing(12),
            provider_rows,
            row![
                button(text(crate::i18n::tr(if state.arena_busy { "Running Arena…" } else { "Race Both Sides" }, &[])).size(14).color(t.on_primary))
                    .on_press_maybe((!state.arena_busy).then_some(Message::Create(CreateMsg::RunArena)))
                    .padding([9, 18])
                    .style(theme::primary_button(t)),
                button(text(crate::i18n::tr(if state.arena_blind { "Blind A/B: On" } else { "Blind A/B: Off" }, &[])).size(13).color(t.fg_soft))
                    .on_press(Message::Create(CreateMsg::ArenaBlind(!state.arena_blind)))
                    .padding([9, 14])
                    .style(theme::secondary_button(t)),
                button(text(crate::i18n::tr(if state.arena_models_busy { "Loading models…" } else { "Refresh provider models" }, &[])).size(12).color(t.fg_soft))
                    .on_press_maybe((!state.arena_models_busy).then_some(Message::Create(CreateMsg::RefreshArenaModels)))
                    .padding([9, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(10),
        ]
        .spacing(10)
        .into(),
    );

    let blind_hidden = state.arena_blind && state.arena_winner.is_none();
    let side_card = |title: &'static str, side: Option<&'a ArenaSide>, pick: &'static str| -> Element<'a, Message> {
        let inner: Element<'a, Message> = if let Some(s) = side {
            let shown_label = if blind_hidden { crate::i18n::tr("Blind {0} (vote to reveal)", std::slice::from_ref(&title.to_string())) } else { s.label.clone() };
            column![
                text(shown_label).size(14).color(t.fg),
                text(crate::i18n::tr("{0} tok · {1} tok/s · {2} ms", &[crate::app::group(s.tokens), crate::i18n::format_fixed(crate::i18n::current(), s.tok_s, 1), crate::app::group(s.elapsed_ms)])).size(12).color(t.muted),
                text(s.text.as_str()).size(13).color(t.fg_soft),
                button(text(crate::i18n::tr(if state.arena_winner.as_deref() == Some(pick) { "Selected Winner" } else { "Vote Winner" }, &[])).size(12))
                    .on_press(Message::Create(CreateMsg::ArenaPick(pick)))
                    .padding([6, 12])
                    .style(theme::secondary_button(t)),
            ]
            .spacing(8)
            .into()
        } else {
            text(crate::i18n::tr("{0}: run an Arena comparison above to inspect speed & answer quality side by side.", &[title.to_string()]))
                .size(13)
                .color(t.muted)
                .into()
        };
        container(card(t, title, inner)).width(Length::Fill).into()
    };

    column![
        setup,
        row![
            side_card("Side A", state.arena_a.as_ref(), "Side A"),
            side_card("Side B", state.arena_b.as_ref(), "Side B"),
        ]
        .spacing(12),
        row![
            text(crate::i18n::tr("Votes — Side A: {0} · Tie: {1} · Side B: {2}", &[crate::app::group(state.arena_votes_a), crate::app::group(state.arena_votes_tie), crate::app::group(state.arena_votes_b)]))
            .size(12)
            .color(t.muted),
            Space::new().width(Length::Fill),
            button(text(crate::i18n::tr(if state.arena_winner.as_deref() == Some("Tie") { "Selected Tie" } else { "Vote Tie" }, &[])).size(12))
                .on_press_maybe((state.arena_a.is_some() && state.arena_b.is_some()).then_some(Message::Create(CreateMsg::ArenaPick("Tie"))))
                .padding([6, 12])
                .style(theme::secondary_button(t)),
        ]
        .align_y(Alignment::Center),
    ]
    .spacing(14)
    .into()
}

fn recipe_view<'a>(state: &'a CreateState, t: Tokens) -> Element<'a, Message> {
    let path_row = row![
        input_field(t, "/path/to/notes.pdf", &state.recipe_path, CreateMsg::RecipePath),
        button(text(crate::i18n::tr("Browse…", &[])).size(12).color(t.fg_soft))
            .on_press(Message::Create(CreateMsg::PickRecipeFile))
            .padding([8, 12])
            .style(theme::secondary_button(t)),
        button(text(crate::i18n::tr(if state.recipe_extract_busy { "Extracting…" } else { "Extract text" }, &[])).size(12).color(t.fg_soft))
            .on_press_maybe((!state.recipe_extract_busy && !state.recipe_path.trim().is_empty()).then_some(Message::Create(CreateMsg::ExtractRecipeFile)))
            .padding([8, 12])
            .style(theme::secondary_button(t)),
    ]
    .spacing(8)
    .align_y(Alignment::Center);

    let ph_sys = crate::i18n::tr("You are a helpful assistant.", &[]);
    let ph_recipe = crate::i18n::tr("Q: ... / A: ... or prompt<TAB>completion (blank line separates blocks)", &[]);
    let mut form_col = column![
        row![
            column![text(crate::i18n::tr("Format (chatml | alpaca | sharegpt)", &[])).size(11).color(t.muted), input_field(t, "chatml", &state.recipe_format, CreateMsg::RecipeFormat)].spacing(4).width(Length::Fill),
            column![text(crate::i18n::tr("Save JSONL Name", &[])).size(11).color(t.muted), input_field(t, "custom_dataset.jsonl", &state.recipe_save_as, CreateMsg::RecipeSaveAs)].spacing(4).width(Length::Fill),
        ]
        .spacing(10),
        text(crate::i18n::tr("Optional System Prompt", &[])).size(11).color(t.muted),
        input_field(t, ph_sys, &state.recipe_system, CreateMsg::RecipeSystem),
        text(crate::i18n::tr("Optional Input File Path (.pdf, .docx, .md, .txt, .json — click Extract text to inspect or leave blank to use text below)", &[])).size(11).color(t.muted),
        path_row,
    ]
    .spacing(10);
    if let Some(status) = &state.recipe_status {
        form_col = form_col.push(text(status.as_str()).size(12).color(t.ok));
    }
    form_col = form_col
        .push(text(crate::i18n::tr("Source Q&A / TAB Pairs / Knowledge Blocks (blank line separates examples)", &[])).size(11).color(t.muted))
        .push(input_field(t, ph_recipe, &state.recipe_text, CreateMsg::RecipeText))
        .push(
            button(text(crate::i18n::tr(if state.recipe_busy { "Building Dataset…" } else { "Build .jsonl Dataset Recipe" }, &[])).size(14).color(t.on_primary))
                .on_press_maybe((!state.recipe_busy).then_some(Message::Create(CreateMsg::BuildRecipe)))
                .padding([9, 18])
                .style(theme::primary_button(t)),
        );

    let form = card(t, "Fine-Tuning Data Recipes (.jsonl Builder)", form_col.into());

    let out_card: Element<'_, Message> = if let Some(out) = &state.recipe_out {
        card(
            t,
            "Generated Recipe",
            column![
                text(crate::i18n::tr("Built {0} {1} examples{2}", &[out.examples.to_string(), out.format.clone(), out.saved_path.as_deref().map(|p| format!(" -> {p}")).unwrap_or_default()])).size(13).color(t.ok),
                text(out.preview.as_str()).size(12).color(t.fg_soft),
            ]
            .spacing(6)
            .into(),
        )
    } else {
        card(
            t,
            "Generated Recipe",
            text(crate::i18n::tr("Convert local markdown, notes, PDFs, or Q&A text into clean ChatML / Alpaca / ShareGPT .jsonl datasets without Python.", &[])).size(13).color(t.muted).into(),
        )
    };

    let datasets_list: Element<'_, Message> = if state.datasets.is_empty() {
        text(crate::i18n::tr("No saved .jsonl datasets yet. Build a recipe above to save one.", &[])).size(12).color(t.muted).into()
    } else {
        state.datasets.iter().fold(column![].spacing(6), |col, d| {
            col.push(
                row![
                    text(crate::i18n::tr_plural("datasets.line", d.examples as i64, &[d.name.clone(), crate::app::group(d.bytes.div_ceil(1024))]))
                        .size(12)
                        .color(t.fg_soft)
                        .width(Length::Fill),
                    button(text(crate::i18n::tr("Preview", &[])).size(11).color(t.fg_soft))
                        .on_press(Message::Create(CreateMsg::LoadDataset(d.name.clone())))
                        .padding([4, 8])
                        .style(theme::secondary_button(t)),
                    button(text(crate::i18n::tr("Delete", &[])).size(11).color(t.danger))
                        .on_press(Message::Create(CreateMsg::DeleteDataset(d.name.clone())))
                        .padding([4, 8])
                        .style(theme::secondary_button(t)),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            )
        })
        .into()
    };

    let blocks_card = recipe_blocks_card(state, t);
    column![form, blocks_card, out_card, card(t, "Saved Datasets", datasets_list)].spacing(14).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_state_switches_tabs_and_builds_video_payload() {
        let mut s = CreateState::default();
        assert_eq!(s.tab, CreateTab::Image);
        s.tab = CreateTab::Video;
        s.frames = "17".into();
        s.fps = "16".into();
        s.seed = "123".into();
        s.video_quant = "q4_k".into();
        assert!(build_media_body(&s).get("model_low_noise").is_none());
        s.video_low_noise = " owner/repo:low.gguf ".into();
        assert_eq!(build_media_body(&s)["model_low_noise"], "owner/repo:low.gguf");
        s.video_format = "avi".into();
        let body = build_media_body(&s);
        assert_eq!(body["num_frames"], json!(17));
        assert_eq!(body["fps"], json!(16));
        assert_eq!(body["seed"], json!(123));
        assert_eq!(body["quant"], json!("q4_k"));
        assert_eq!(body["response_format"], json!("avi"));
        assert_eq!(body["guidance"], json!(3.5));
    }

    #[test]
    fn step_cache_is_sent_for_pictures_and_videos_when_set() {
        let mut s = CreateState::default();
        assert!(build_media_body(&s).get("step_cache").is_none(), "off by default");
        for (typed, sent) in [("0", None), ("0.0", None), ("abc", None), ("0.12", Some(0.12)), (" 0,2 ", Some(0.2)), ("7", Some(7.0))] {
            let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::StepCache(typed.into()));
            assert_eq!(build_media_body(&s).get("step_cache").and_then(Value::as_f64), sent, "{typed:?}");
        }
        s.tab = CreateTab::Video;
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::StepCache("0.15".into()));
        assert_eq!(build_media_body(&s).get("step_cache").and_then(Value::as_f64), Some(0.15));
    }

    #[test]
    fn a_generated_video_is_played_and_its_progress_survives_a_lost_answer() {
        let mut png_bytes = Vec::new();
        {
            let mut e = png::Encoder::new(&mut png_bytes, 880, 4);
            e.set_color(png::ColorType::Rgb);
            e.set_animated(3, 0).unwrap();
            let mut w = e.write_header().unwrap();
            (0..3u8).for_each(|i| w.write_image_data(&[i * 100; 880 * 4 * 3]).unwrap());
        }
        let frames = animation_frames(&png_bytes);
        assert_eq!(frames.iter().map(|f| (f.0, f.1, f.2[0])).collect::<Vec<_>>(), [(440, 2, 0), (440, 2, 100), (440, 2, 200)]);
        assert!(animation_frames(b"no picture").is_empty());

        let mut s = CreateState { busy: true, tab: CreateTab::Video, ..CreateState::default() };
        let out = GeneratedMedia { kind: "video".into(), png_bytes, frames, fps: 8, file: None, summary: String::new(), gif_url: None, avi_url: None };
        let base = "http://127.0.0.1:9";
        assert!(update(&mut s, base, CreateMsg::VideoStatusLoaded(Err("gone".into()))).units() > 0);
        assert!(update(&mut s, base, CreateMsg::VideoStatusLoaded(Ok((false, String::new(), 0, 0)))).units() > 0);
        let _ = update(&mut s, base, CreateMsg::Generated(Ok(out)));
        assert_eq!((s.preview_frames.len(), s.preview_at, s.preview_fps, s.busy), (3, 0, 8, false));
        for want in [1, 2, 0] {
            let _ = update(&mut s, base, CreateMsg::PreviewTick);
            assert_eq!(s.preview_at, want);
        }
        assert_eq!(update(&mut s, base, CreateMsg::VideoStatusLoaded(Err("gone".into()))).units(), 0);

        s.checkpoint_path = "model".into();
        s.video_start_image = "/no/such/picture.png".into();
        let _ = update(&mut s, base, CreateMsg::Generate);
        assert!(!s.busy && s.error.as_deref().unwrap_or_default().contains("/no/such/picture.png"));
    }

    #[test]
    fn create_presets_and_blind_arena_toggle_update_state() {
        let mut s = CreateState::default();
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::ApplyMediaPreset("hd_1024"));
        assert_eq!(s.size, "1024x1024");
        assert_eq!(s.steps, "8");
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::Generate);
        assert!(s.error.as_deref().unwrap_or_default().contains("diffusers"));
        s.tab = CreateTab::Video;
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::ApplyMediaPreset("wan_832x480"));
        assert_eq!(s.size, "832x480");
        assert_eq!(s.frames, "17");
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::Generate);
        assert!(s.error.as_deref().unwrap_or_default().contains("Wan"));
        let _ = update(&mut s, "http://127.0.0.1:9", CreateMsg::ArenaBlind(true));
        assert!(s.arena_blind);
    }

    #[test]
    fn gallery_thumb_path_prefers_preview_url_then_image_url_then_file() {
        let vid = GalleryItem {
            id: "1".into(),
            file: "clip.gif".into(),
            kind: "video".into(),
            prompt: "p".into(),
            size: "512x512".into(),
            family: "flow".into(),
            url: "/api/studio/media/file/clip.gif".into(),
            preview_url: "/api/studio/media/file/clip.png".into(),
            avi_url: "/api/studio/media/file/clip.avi".into(),
        };
        assert_eq!(thumb_path_for(&vid).as_deref(), Some("/api/studio/media/file/clip.png"));
        let img = GalleryItem { preview_url: String::new(), kind: "image".into(), url: String::new(), file: "a b.png".into(), ..vid.clone() };
        assert_eq!(thumb_path_for(&img).as_deref(), Some("/api/studio/media/file/a%20b.png"));
        let vid_no_preview = GalleryItem { preview_url: String::new(), ..vid };
        assert_eq!(thumb_path_for(&vid_no_preview), None);
    }

    #[test]
    fn save_media_bytes_strips_traversal_and_writes_clean_file() {
        let dir = std::env::temp_dir().join(format!("fllm-media-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let saved = save_media_bytes(&dir, "../evil/shot.png", b"PNG").unwrap();
        assert!(saved.ends_with("shot.png"));
        assert_eq!(std::fs::read(&saved).unwrap(), b"PNG");
        assert!(save_media_bytes(&dir, "..", b"PNG").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arena_routes_provider_models_and_parses_provider_list() {
        let list = json!({"models": [
            {"provider": "openrouter", "provider_name": "OpenRouter", "id": "qwen/qwen3-coder"},
            {"provider": "", "id": "bad"},
            {"provider": "openai", "id": "gpt-4o-mini"}
        ]});
        let parsed = parse_provider_models(&list);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].spec, "provider:openrouter:qwen/qwen3-coder");
        assert_eq!(parsed[1].label, "openai · gpt-4o-mini");

        let (ep_cloud, body_cloud) = arena_request_spec("provider:openrouter:qwen/qwen3-coder", 0.3, "hi");
        assert_eq!(ep_cloud, "/api/studio/providers/chat");
        assert_eq!(body_cloud["provider"], "openrouter");
        assert_eq!(body_cloud["request"]["model"], "qwen/qwen3-coder");

        let (ep_local, body_local) = arena_request_spec("default", 0.7, "hi");
        assert_eq!(ep_local, "/v1/chat/completions");
        assert!(body_local.get("model").is_none());
    }

    #[test]
    fn format_extract_status_reports_chars_pages_and_truncation() {
        let msg = format_extract_status("spec.pdf", &json!({"text": "hello", "pages": 3, "truncated": true}));
        assert_eq!(msg, "Extracted 5 chars from spec.pdf · 3 page(s) · truncated to server limit");
    }
}
