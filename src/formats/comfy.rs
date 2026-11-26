//! ComfyUI image-generation support: builds a default text-to-image node
//! graph in ComfyUI's **API (prompt) format**, and parses the `/history`
//! reply to find the rendered image files.
//!
//! ComfyUI has no OpenAI-style `/images` endpoint. A render is a three-step
//! dance against its HTTP API: `POST /prompt` with a node graph returns a
//! `prompt_id`; `GET /history/{prompt_id}` reports the run's outputs once it
//! finishes; and `GET /view?filename=...` fetches each output image's bytes.
//! `provider::generate_image_comfy` drives those steps; this module owns the
//! graph shape and the history parsing.

use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::ComfyConfig;

/// Builds the standard txt2img graph
/// (`CheckpointLoaderSimple -> CLIPTextEncode x2 -> KSampler ->
/// VAEDecode -> SaveImage`) for `prompt`, using `cfg`'s checkpoint and
/// sampler defaults. `seed` randomizes each render.
pub fn txt2img_graph(cfg: &ComfyConfig, prompt: &str, seed: u64) -> Value {
    json!({
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": cfg.steps,
                "cfg": cfg.cfg,
                "sampler_name": cfg.sampler,
                "scheduler": cfg.scheduler,
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": cfg.checkpoint },
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": { "width": cfg.width, "height": cfg.height, "batch_size": 1 },
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": prompt, "clip": ["4", 1] },
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": cfg.negative_prompt, "clip": ["4", 1] },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": { "samples": ["3", 0], "vae": ["4", 2] },
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": { "filename_prefix": "router", "images": ["8", 0] },
        },
    })
}

/// A single rendered image, as `/history` reports it under a node's
/// `images` output. These become `/view` query parameters to fetch the bytes.
#[derive(Debug, Clone, Deserialize)]
pub struct ComfyImageRef {
    pub filename: String,
    #[serde(default)]
    pub subfolder: String,
    #[serde(rename = "type", default)]
    pub kind: String,
}

/// `POST /prompt` reply.
#[derive(Debug, Deserialize)]
pub struct PromptResponse {
    pub prompt_id: String,
}

/// Pulls every output image out of a `GET /history/{prompt_id}` body for the
/// given `prompt_id`. Returns `None` while the run is still absent from
/// history (not yet finished); `Some(vec)` once it is present (possibly empty
/// if the graph saved nothing).
pub fn images_from_history(history: &Value, prompt_id: &str) -> Option<Vec<ComfyImageRef>> {
    let outputs = history.get(prompt_id)?.get("outputs")?.as_object()?;
    let mut images = Vec::new();
    for node in outputs.values() {
        if let Some(arr) = node.get("images").and_then(|v| v.as_array()) {
            for img in arr {
                if let Ok(r) = serde_json::from_value::<ComfyImageRef>(img.clone()) {
                    images.push(r);
                }
            }
        }
    }
    Some(images)
}

/// Best-effort image MIME type from a rendered file's extension (ComfyUI
/// SaveImage writes PNG by default).
pub fn mime_from_filename(name: &str) -> String {
    let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "image/png",
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> ComfyConfig {
        ComfyConfig {
            models: vec!["sdxl".to_string()],
            checkpoint: "sd_xl_base_1.0.safetensors".to_string(),
            steps: 20,
            cfg: 7.0,
            sampler: "euler".to_string(),
            scheduler: "normal".to_string(),
            width: 1024,
            height: 768,
            negative_prompt: "blurry".to_string(),
            timeout_secs: 180,
        }
    }

    #[test]
    fn graph_wires_checkpoint_prompt_and_sampler() {
        let g = txt2img_graph(&cfg(), "a red fox", 42);
        assert_eq!(g["4"]["inputs"]["ckpt_name"], "sd_xl_base_1.0.safetensors");
        assert_eq!(g["6"]["inputs"]["text"], "a red fox");
        assert_eq!(g["7"]["inputs"]["text"], "blurry");
        assert_eq!(g["3"]["inputs"]["seed"], 42);
        assert_eq!(g["3"]["inputs"]["steps"], 20);
        assert_eq!(g["5"]["inputs"]["width"], 1024);
        assert_eq!(g["5"]["inputs"]["height"], 768);
    }

    #[test]
    fn history_extracts_images_once_present() {
        let history = json!({
            "pid-1": {"outputs": {"9": {"images": [
                {"filename": "router_0001.png", "subfolder": "", "type": "output"}
            ]}}}
        });
        let imgs = images_from_history(&history, "pid-1").unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].filename, "router_0001.png");
        assert_eq!(imgs[0].kind, "output");
        // A prompt id not yet in history reads as "still running".
        assert!(images_from_history(&history, "pid-missing").is_none());
    }
}
