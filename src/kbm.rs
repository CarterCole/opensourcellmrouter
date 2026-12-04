//! The router's models as structured data in the kbm model vocabulary
//! (<https://kb.cartercole.net/ns/model>), served as JSON-LD at
//! `GET /v1/models.jsonld`. See `docs/models.md`.
//!
//! Each model the router serves (the same list as `GET /v1/models`) is a
//! `kbm:Model` with its `kbm:modelId`, and where known its
//! `kbm:contextWindowTokens`, `kbm:inputModality`/`kbm:outputModality`,
//! `kbm:inFamily` (a `kbm:ModelFamily`) and `kbm:hasCapability`. The id is the
//! router's own; every other fact comes from a `[models."<id>"]` config entry
//! first, then from what the provider reported at discovery.

use std::collections::{BTreeMap, BTreeSet};

use axum::http::{HeaderMap, Uri, header};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::provider::ModelInfo;
use crate::router::ModelRouter;

/// The kbm vocabulary's namespace.
pub const NAMESPACE: &str = "https://kb.cartercole.net/ns/model#";

/// Where the document is served.
pub const PATH: &str = "/v1/models.jsonld";

/// A kind of content a model consumes or produces: the canonical members of
/// kbm's modality scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
}

impl Modality {
    /// The modality a provider's name for one stands for: `"text"`,
    /// `"image"`, `"audio"`, `"video"`. Others (OpenRouter's `"file"`,
    /// `"embeddings"`) have no kbm term.
    fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "text" => Some(Modality::Text),
            "image" => Some(Modality::Image),
            "audio" => Some(Modality::Audio),
            "video" => Some(Modality::Video),
            _ => None,
        }
    }

    fn term(self) -> &'static str {
        match self {
            Modality::Text => "kbm:Text",
            Modality::Image => "kbm:Image",
            Modality::Audio => "kbm:Audio",
            Modality::Video => "kbm:Video",
        }
    }
}

/// The kbm capability a router capability tag stands for, if it has one.
fn capability_term(tag: &str) -> Option<&'static str> {
    match tag {
        "tools" => Some("kbm:ToolUse"),
        "structured_outputs" => Some("kbm:StructuredOutput"),
        _ => None,
    }
}

/// One model, as the document describes it. `None` means unknown; an empty
/// list of modalities means none (an embedding model outputs no text).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Description {
    pub model_id: String,
    pub family: Option<String>,
    pub context_window: Option<u64>,
    pub input: Option<Vec<Modality>>,
    pub output: Option<Vec<Modality>>,
    /// kbm capability terms, e.g. `"kbm:ToolUse"`.
    pub capabilities: Vec<&'static str>,
}

/// Describes every model the router serves, sorted by id. A model served by
/// more than one provider is described once: a config entry's facts first,
/// then the first provider (by name) that reported each fact.
pub fn describe(router: &ModelRouter) -> Vec<Description> {
    let mut providers_of: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (model, provider) in router.known_models() {
        providers_of.entry(model).or_default().push(provider);
    }
    providers_of
        .into_iter()
        .map(|(model, mut providers)| {
            providers.sort();
            let infos: Vec<&ModelInfo> = providers.iter().filter_map(|p| router.model_info(p, &model)).collect();
            let facts = router.configured_facts(&model);
            let reported = |pick: fn(&ModelInfo) -> Option<&Vec<String>>| {
                infos.iter().find_map(|i| pick(i)).map(|names| modalities(names))
            };
            let capabilities: BTreeSet<&'static str> = router
                .capabilities_of(&model)
                .unwrap_or_default()
                .iter()
                .filter_map(|tag| capability_term(tag))
                .collect();
            Description {
                family: facts
                    .and_then(|f| f.family.clone())
                    .or_else(|| infos.iter().find_map(|i| i.family.clone()))
                    .filter(|f| !f.trim().is_empty()),
                context_window: facts
                    .and_then(|f| f.context_window)
                    .or_else(|| infos.iter().find_map(|i| i.context_length))
                    .filter(|&n| n > 0),
                input: facts
                    .and_then(|f| f.input_modalities.as_deref().map(sorted))
                    .or_else(|| reported(|i| i.input_modalities.as_ref())),
                output: facts
                    .and_then(|f| f.output_modalities.as_deref().map(sorted))
                    .or_else(|| reported(|i| i.output_modalities.as_ref())),
                capabilities: capabilities.into_iter().collect(),
                model_id: model,
            }
        })
        .collect()
}

/// The kbm modalities among a provider's modality names, in kbm's order.
fn modalities(names: &[String]) -> Vec<Modality> {
    let known: Vec<Modality> = names.iter().filter_map(|n| Modality::from_name(n)).collect();
    sorted(&known)
}

fn sorted(modalities: &[Modality]) -> Vec<Modality> {
    modalities.iter().copied().collect::<BTreeSet<_>>().into_iter().collect()
}

/// The JSON-LD document: a `kbm:Model` node per model and a
/// `kbm:ModelFamily` node per family they name. Node IRIs are fragments of
/// `document` (the URL the document is served at, from [`document_iri`]):
/// `#model/<id>` and `#family/<name>`.
pub fn document(models: &[Description], document: &str) -> Value {
    let model_iri = |id: &str| format!("{document}#model/{}", encode_fragment(id));
    let family_iri = |name: &str| format!("{document}#family/{}", encode_fragment(name));
    let terms = |modalities: &[Modality]| modalities.iter().map(|m| m.term()).collect::<Vec<_>>();

    let families: BTreeSet<&str> = models.iter().filter_map(|m| m.family.as_deref()).collect();
    let mut graph: Vec<Value> = families
        .into_iter()
        .map(|name| json!({"@id": family_iri(name), "@type": "kbm:ModelFamily", "label": name}))
        .collect();
    for model in models {
        let mut node = Map::new();
        node.insert("@id".into(), json!(model_iri(&model.model_id)));
        node.insert("@type".into(), json!("kbm:Model"));
        node.insert("modelId".into(), json!(model.model_id));
        if let Some(tokens) = model.context_window {
            node.insert("contextWindowTokens".into(), json!(tokens));
        }
        if let Some(input) = &model.input {
            node.insert("inputModality".into(), json!(terms(input)));
        }
        if let Some(output) = &model.output {
            node.insert("outputModality".into(), json!(terms(output)));
        }
        if let Some(family) = &model.family {
            node.insert("inFamily".into(), json!(family_iri(family)));
        }
        if !model.capabilities.is_empty() {
            node.insert("hasCapability".into(), json!(model.capabilities));
        }
        graph.push(Value::Object(node));
    }

    json!({
        "@context": {
            "kbm": NAMESPACE,
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "xsd": "http://www.w3.org/2001/XMLSchema#",
            "label": "rdfs:label",
            "modelId": "kbm:modelId",
            "contextWindowTokens": {"@id": "kbm:contextWindowTokens", "@type": "xsd:integer"},
            "inFamily": {"@id": "kbm:inFamily", "@type": "@id"},
            "inputModality": {"@id": "kbm:inputModality", "@type": "@id", "@container": "@set"},
            "outputModality": {"@id": "kbm:outputModality", "@type": "@id", "@container": "@set"},
            "hasCapability": {"@id": "kbm:hasCapability", "@type": "@id", "@container": "@set"},
        },
        "@graph": graph,
    })
}

/// The URL the client fetched the document at, which its node IRIs hang
/// off: `X-Forwarded-Proto` (`http` or `https`; default `http`), then the
/// `Host` header (or the request's authority, for HTTP/2), then [`PATH`]. A
/// host with characters no host name has is replaced by `localhost`, so the
/// header can't put anything else into an IRI.
pub fn document_iri(headers: &HeaderMap, uri: &Uri) -> String {
    let scheme = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(',').next())
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| v == "http" || v == "https")
        .unwrap_or_else(|| "http".to_string());
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .or_else(|| uri.authority().map(|a| a.as_str()))
        .filter(|h| {
            !h.is_empty()
                && h.len() <= 255
                && h.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':' | b'[' | b']'))
        })
        .unwrap_or("localhost");
    format!("{scheme}://{host}{PATH}")
}

/// Percent-encodes `s` for an IRI fragment, keeping the unreserved set
/// (`A-Z a-z 0-9 - . _ ~`) and `:`, `@`, `/`, which model ids use
/// (`llama3.2:3b`, `openai/gpt-4o`).
fn encode_fragment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b':' | b'@' | b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc_iri(headers: &[(&str, &str)], uri: &str) -> String {
        let mut map = HeaderMap::new();
        for (name, value) in headers {
            map.insert(axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap(), value.parse().unwrap());
        }
        document_iri(&map, &uri.parse().unwrap())
    }

    #[test]
    fn document_iri_follows_the_request() {
        assert_eq!(doc_iri(&[("host", "router.lan:8080")], PATH), "http://router.lan:8080/v1/models.jsonld");
        assert_eq!(
            doc_iri(&[("host", "router.example.com"), ("x-forwarded-proto", "HTTPS, http")], PATH),
            "https://router.example.com/v1/models.jsonld"
        );
        assert_eq!(doc_iri(&[("host", "[::1]:8080")], PATH), "http://[::1]:8080/v1/models.jsonld");
        // HTTP/2 has no Host header; the authority stands in.
        assert_eq!(doc_iri(&[], "http://h2.lan/v1/models.jsonld"), "http://h2.lan/v1/models.jsonld");
        // Nothing usable: localhost, and an odd scheme is ignored.
        assert_eq!(doc_iri(&[("x-forwarded-proto", "javascript")], PATH), "http://localhost/v1/models.jsonld");
        assert_eq!(doc_iri(&[("host", "a.lan/#x")], PATH), "http://localhost/v1/models.jsonld");
    }

    #[test]
    fn fragments_keep_model_ids_readable() {
        assert_eq!(encode_fragment("llama3.2:3b"), "llama3.2:3b");
        assert_eq!(encode_fragment("openai/gpt-4o"), "openai/gpt-4o");
        assert_eq!(encode_fragment("my model#2"), "my%20model%232");
        assert_eq!(encode_fragment("café"), "caf%C3%A9");
    }

    #[test]
    fn provider_modality_names_map_to_kbm_terms() {
        let names = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(modalities(&names(&["image", "text", "file", "Text"])), vec![Modality::Text, Modality::Image]);
        assert_eq!(modalities(&names(&["embeddings"])), Vec::<Modality>::new());
        assert_eq!(capability_term("tools"), Some("kbm:ToolUse"));
        assert_eq!(capability_term("structured_outputs"), Some("kbm:StructuredOutput"));
        assert_eq!(capability_term("vision"), None);
    }

    #[test]
    fn document_has_a_node_per_model_and_family() {
        let models = vec![
            Description {
                model_id: "gemma3:4b".into(),
                family: Some("gemma3".into()),
                context_window: Some(131072),
                input: Some(vec![Modality::Text, Modality::Image]),
                output: Some(vec![Modality::Text]),
                capabilities: vec!["kbm:ToolUse"],
            },
            Description { model_id: "gemma3:12b".into(), family: Some("gemma3".into()), ..Default::default() },
            Description {
                model_id: "nomic-embed-text".into(),
                input: Some(vec![Modality::Text]),
                output: Some(vec![]),
                ..Default::default()
            },
        ];
        let doc = document(&models, "http://r/v1/models.jsonld");
        assert_eq!(doc["@context"]["kbm"], NAMESPACE);
        let graph = doc["@graph"].as_array().unwrap();
        assert_eq!(graph.len(), 4, "one family node, shared, and three models: {graph:#?}");
        assert_eq!(
            graph[0],
            json!({"@id": "http://r/v1/models.jsonld#family/gemma3", "@type": "kbm:ModelFamily", "label": "gemma3"})
        );
        assert_eq!(
            graph[1],
            json!({
                "@id": "http://r/v1/models.jsonld#model/gemma3:4b",
                "@type": "kbm:Model",
                "modelId": "gemma3:4b",
                "contextWindowTokens": 131072,
                "inputModality": ["kbm:Text", "kbm:Image"],
                "outputModality": ["kbm:Text"],
                "inFamily": "http://r/v1/models.jsonld#family/gemma3",
                "hasCapability": ["kbm:ToolUse"],
            })
        );
        // Unknown facts are left out rather than written as null.
        assert_eq!(
            graph[2],
            json!({
                "@id": "http://r/v1/models.jsonld#model/gemma3:12b",
                "@type": "kbm:Model",
                "modelId": "gemma3:12b",
                "inFamily": "http://r/v1/models.jsonld#family/gemma3",
            })
        );
        // An embedding model outputs none of kbm's modalities.
        assert_eq!(graph[3]["outputModality"], json!([]));
        assert!(graph[3].get("inFamily").is_none());
    }
}
