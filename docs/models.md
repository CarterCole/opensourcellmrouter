# Models as structured data (kbm)

`GET /v1/models.jsonld` lists the models the router serves as JSON-LD in the
kbm model vocabulary from kb.cartercole.net
(<https://kb.cartercole.net/ns/model>). It's the same list as `GET /v1/models`,
and it sits behind the same API key.

Each model is a `kbm:Model` with:

| Property | Value | Source, first that has it |
|---|---|---|
| `kbm:modelId` | the id clients send as `model` | the router |
| `kbm:contextWindowTokens` | context window, in the vendor's tokens | `[models."<id>"] context_window`; the provider (OpenRouter `context_length`, Gemini `inputTokenLimit`, Ollama's `/api/show`) |
| `kbm:inputModality` | `kbm:Text`, `kbm:Image`, `kbm:Audio`, `kbm:Video` | `input_modalities`; the provider (OpenRouter and numes `architecture`, Ollama capability tags) |
| `kbm:outputModality` | the same terms; `[]` for an embedding model | `output_modalities`; the provider (as above, plus Gemini and ComfyUI image models) |
| `kbm:inFamily` | a `kbm:ModelFamily` node, `rdfs:label`led with the family's name | `family`; Ollama's `/api/show` `details.family` |
| `kbm:hasCapability` | `kbm:ToolUse`, `kbm:StructuredOutput` | the model's `tools` / `structured_outputs` capability tags (see `GET /v1/models`) |

A fact nobody reports is left out, not written as null. A model several
providers serve is described once: its config entry first, then the first
provider (by name) that reported each fact. Provider modality names kbm has
no term for (OpenRouter's `file`) are dropped.

Ollama reports a family and a context window for every model it has pulled.
That is the trained window (`<architecture>.context_length`), not the
`num_ctx` a server runs the model with. Anthropic and OpenAI report neither,
so give those models a config entry.

## Config

```toml
[models."claude-opus-5-5"]
family            = "claude"
context_window    = 200000
input_modalities  = ["text", "image"]
output_modalities = ["text"]
```

Every field is optional and wins over what the provider reported. A modality
other than `text`, `image`, `audio` or `video`, or a misspelt field, stops the
router at startup. An entry for a model no provider serves is logged as a
warning and not listed.

## Example

```bash
curl -s -H "Authorization: Bearer $ROUTER_API_KEY" http://localhost:8080/v1/models.jsonld
```

```json
{
  "@context": {
    "kbm": "https://kb.cartercole.net/ns/model#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "label": "rdfs:label",
    "modelId": "kbm:modelId",
    "contextWindowTokens": {"@id": "kbm:contextWindowTokens", "@type": "xsd:integer"},
    "inFamily": {"@id": "kbm:inFamily", "@type": "@id"},
    "inputModality": {"@id": "kbm:inputModality", "@type": "@id", "@container": "@set"},
    "outputModality": {"@id": "kbm:outputModality", "@type": "@id", "@container": "@set"},
    "hasCapability": {"@id": "kbm:hasCapability", "@type": "@id", "@container": "@set"}
  },
  "@graph": [
    {
      "@id": "http://localhost:8080/v1/models.jsonld#family/gemma3",
      "@type": "kbm:ModelFamily",
      "label": "gemma3"
    },
    {
      "@id": "http://localhost:8080/v1/models.jsonld#model/gemma3:4b",
      "@type": "kbm:Model",
      "modelId": "gemma3:4b",
      "contextWindowTokens": 131072,
      "inputModality": ["kbm:Text", "kbm:Image"],
      "outputModality": ["kbm:Text"],
      "inFamily": "http://localhost:8080/v1/models.jsonld#family/gemma3",
      "hasCapability": ["kbm:ToolUse"]
    }
  ]
}
```

Node IRIs are fragments of the URL the document was fetched at:
`#model/<id>` and `#family/<name>`. The scheme is `X-Forwarded-Proto` when a
proxy sets it, and the host is the request's `Host`. Families are matched by
exact name, so `gemma3` from Ollama and `Gemma 3` from config are two families.

kbrepo's datastore loads the document as it is, e.g. with rdflib:
`Dataset().parse(data=text, format="json-ld")`.

## Not covered

- Models matched only by a `prefix` rule aren't listed, the same as in
  `GET /v1/models`: a prefix stands for names that can't be listed.
- The router doesn't read ollama.com's model library. Its terms of service
  forbid automated access without Ollama's permission, even though its
  robots.txt allows `/library`. A model's own Ollama server reports the same
  facts through `/api/show`.
