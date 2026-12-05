//! W3C trace context (`traceparent` / `tracestate`) across the router.
//!
//! Inbound: [`extract`] reads a caller's trace context from the request
//! headers, so the router's `request` span joins the caller's trace instead
//! of starting a new one. Outbound: [`SendTraced::send_traced`] writes the
//! upstream call's span into the request headers, so a provider (or the
//! next service) that reads them continues the same trace.
//!
//! Both go through the global text-map propagator, which `main` sets to
//! [`opentelemetry_sdk::propagation::TraceContextPropagator`] only when
//! `[telemetry] enabled = true`. With telemetry off the global propagator is
//! the no-op one: nothing is read and no header is added.

use std::future::Future;
use std::sync::OnceLock;

use axum::http::HeaderMap;
use opentelemetry::propagation::{Extractor, Injector};
use reqwest::RequestBuilder;
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;

static ENABLED: OnceLock<bool> = OnceLock::new();

/// Records whether OTel export is on. Called once, from `init_telemetry`.
pub fn set_enabled(enabled: bool) {
    let _ = ENABLED.set(enabled);
}

/// Whether OTel export is on: the `request` span's level and graceful
/// shutdown depend on it. False until `init_telemetry` has run.
pub fn enabled() -> bool {
    ENABLED.get().copied().unwrap_or(false)
}

struct HeaderExtractor<'a>(&'a HeaderMap);

impl Extractor for HeaderExtractor<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(|v| v.to_str().ok())
    }

    fn keys(&self) -> Vec<&str> {
        self.0.keys().map(|k| k.as_str()).collect()
    }
}

struct VecInjector(Vec<(String, String)>);

impl Injector for VecInjector {
    fn set(&mut self, key: &str, value: String) {
        self.0.push((key.to_string(), value));
    }
}

/// The trace context a caller sent, if any.
pub fn extract(headers: &HeaderMap) -> opentelemetry::Context {
    opentelemetry::global::get_text_map_propagator(|p| p.extract(&HeaderExtractor(headers)))
}

/// Makes `span` a child of the caller's trace, when the caller sent one.
pub fn set_remote_parent(span: &tracing::Span, headers: &HeaderMap) {
    use opentelemetry::trace::TraceContextExt;

    let parent = extract(headers);
    if parent.span().span_context().is_valid() {
        let _ = span.set_parent(parent);
    }
}

/// The headers that carry `span`'s trace context to the next hop. Empty when
/// telemetry is off or the span isn't recorded.
pub fn headers_for(span: &tracing::Span) -> Vec<(String, String)> {
    let context = span.context();
    let mut injector = VecInjector(Vec::new());
    opentelemetry::global::get_text_map_propagator(|p| p.inject_context(&context, &mut injector));
    injector.0
}

/// `send()` inside a span whose trace context also goes upstream.
pub trait SendTraced {
    fn send_traced(self, span: tracing::Span) -> impl Future<Output = reqwest::Result<reqwest::Response>> + Send;
}

impl SendTraced for RequestBuilder {
    fn send_traced(self, span: tracing::Span) -> impl Future<Output = reqwest::Result<reqwest::Response>> + Send {
        let mut rb = self;
        for (name, value) in headers_for(&span) {
            rb = rb.header(name, value);
        }
        rb.send().instrument(span)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opentelemetry::trace::{TraceContextExt, TracerProvider as _};
    use tracing_subscriber::layer::SubscriberExt;

    const TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4736";

    /// A subscriber with an OTel layer, and the W3C propagator installed.
    fn with_otel<T>(f: impl FnOnce() -> T) -> T {
        opentelemetry::global::set_text_map_propagator(opentelemetry_sdk::propagation::TraceContextPropagator::new());
        let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
            .with_sampler(opentelemetry_sdk::trace::Sampler::ParentBased(Box::new(
                opentelemetry_sdk::trace::Sampler::TraceIdRatioBased(0.0),
            )))
            .build();
        let subscriber =
            tracing_subscriber::registry().with(tracing_opentelemetry::layer().with_tracer(provider.tracer("test")));
        tracing::subscriber::with_default(subscriber, f)
    }

    fn inbound() -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("traceparent", format!("00-{TRACE_ID}-00f067aa0ba902b7-01").parse().unwrap());
        headers
    }

    #[test]
    fn a_callers_trace_is_continued_and_passed_on() {
        let out = with_otel(|| {
            let span = tracing::info_span!("request");
            set_remote_parent(&span, &inbound());
            assert_eq!(span.context().span().span_context().trace_id().to_string(), TRACE_ID);
            let child = span.in_scope(|| tracing::info_span!("provider.http"));
            headers_for(&child)
        });
        let traceparent = out.iter().find(|(k, _)| k == "traceparent").map(|(_, v)| v.as_str()).unwrap();
        // Same trace, a new span id, and sampled: the parent-based sampler
        // follows the caller's decision even though the ratio here is 0.
        assert!(traceparent.starts_with(&format!("00-{TRACE_ID}-")), "{traceparent}");
        assert!(!traceparent.contains("00f067aa0ba902b7"), "{traceparent}");
        assert!(traceparent.ends_with("-01"), "{traceparent}");
    }

    #[test]
    fn no_caller_trace_means_a_new_root() {
        let trace_id = with_otel(|| {
            let span = tracing::info_span!("request");
            set_remote_parent(&span, &HeaderMap::new());
            span.context().span().span_context().trace_id()
        });
        assert_ne!(trace_id.to_string(), TRACE_ID);
    }
}
