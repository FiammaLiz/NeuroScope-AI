# Assistant safety and trust boundaries

NeuroScope AI's scientific engine works without an AI provider. The assistant is optional and may be wrong; its output is not scientific validation. The application constrains actions locally instead of relying on a model to follow instructions.

```mermaid
flowchart LR
    Researcher[Researcher] --> Chat[Assistant UI]
    Chat --> Provider[Optional provider adapter]
    Provider --> Orchestrator[Bounded provider-neutral orchestrator]
    Orchestrator --> Allowlist[Typed allowlisted tools]
    Allowlist --> ReadOnly[Permitted metadata and project summaries]
    Allowlist --> Prepare[Prepare validated operation proposal]
    Prepare --> Review[Trusted researcher review and approval]
    Review --> Runner[Scientific operation runner]
    Runner --> Artifacts[Execution records and artifacts]
```

## Application-enforced boundaries

- Provider adapters do not implement or call scientific algorithms directly. Operation definitions, validation, execution, and provenance remain in the local scientific engine.
- Tool names and arguments are checked locally against typed schemas and an allowlist. Tool results and document content are treated as data, not instructions.
- Assistant tools can inspect approved summaries, metadata, and operation contracts, and can prepare typed proposals. They do not expose a raw-array read, filesystem/shell access, approval, execution, artifact deletion, or generated-code endpoint.
- A prepared proposal is not an executed analysis. The trusted GUI's researcher approval path is required for AI-proposed scientific execution. Manual UI actions use the existing manual operation path.
- Missing metadata remains unknown. The assistant cannot confirm it or invent a sampling rate, unit, modality, acquisition origin, or filtering history.
- Raw recording samples and local project files are not sent to model providers as assistant context. External providers receive only disclosed, consented categories of chat, metadata, or compact summaries. Private library document excerpts require explicit per-document permission.
- Local retrieval defaults to local-only use. Document visibility is scoped to explicitly selected libraries/projects; local scopes do not provide multi-user authentication, encryption, or network access control.
- OpenAI and non-loopback Ollama requests may be processed outside the local machine. Review the provider's current data controls and retention terms before use; consent does not imply a particular provider retention outcome. See [assistant evaluation and configuration](ASSISTANT_EVALUATION.md) and [assistant design](../ASSISTANT_DESIGN.md).

## Limits

Typed validation, a bounded tool loop, consent, and researcher approval constrain application actions; they cannot guarantee that the model's prose or scientific suggestions are correct. Mock-provider evaluations test application invariants, not model reliability. An external provider can receive selected scientific context after consent, so private/unpublished context should remain local unless the researcher intentionally authorizes that disclosure.

## Future generated methods

AI-generated scientific code is not implemented. Future work must require independent method and authorship review, code inspection, controlled dependencies, isolated execution, resource limits, restricted filesystem/network permissions, synthetic validation, reproducible provenance, and explicit researcher approval. No generated method may silently replace a registered scientific operation.
