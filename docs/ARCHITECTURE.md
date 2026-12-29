# NeuroScope AI architecture

This document describes the current software at a component level and separates it from planned extensions. The PySide6 application coordinates interaction; scientific validation and algorithms live in provider-independent modules.

```mermaid
flowchart TB
    Sources[Numeric files and configured variables] --> Loaders[Loaders and lazy HDF5 sources]
    Loaders --> Profiles[Dataset profiles and metadata confidence]
    Profiles --> SourcesRegistry[Session signal-source registry]
    SourcesRegistry --> Explore[Exploration and bounded visualization]
    SourcesRegistry --> Access[Controlled DataReference access]
    Operations[Typed operation definitions] --> Registry[OperationRegistry]
    Registry --> Capabilities[Signal capability catalog]
    Capabilities --> Library[Analysis Library and contextual tools]
    Access --> Runner[Prepare, approve, execute runner]
    Registry --> Runner
    Runner --> Records[Execution history and project artifacts]
    Records --> Views[Waveform, ISI, MUA and pipeline views]
    Pipelines[Versioned pipeline definitions] --> Runner
    Assistant[OpenAI / Ollama adapters] --> Orchestrator[Provider-neutral orchestration]
    Orchestrator --> Tools[Allowlisted typed tools]
    Tools --> Registry
    Tools --> Profiles
```

## Data and metadata

- `neuroscope.data.loaders` validates numeric NPY, CSV, TXT, classic MAT, and numeric MATLAB v7.3/HDF5 sources. v7.3 access uses `data.hdf5_source` for bounded reads; supported MATLAB structures are limited to numeric datasets.
- `mat_setup` and `dataset_setup` discover and configure numeric MATLAB variables. Dataset profiles carry orientation, shape/type, and metadata values with confidence states.
- `SignalSourceRegistry` keeps independently configured sources available to the GUI. A source may be visualized without changing the active analysis source.
- `exploration` uses sample indices as the base coordinate. A confirmed sampling rate supports source-relative seconds; it does not supply an acquisition origin.

## Scientific operations and discovery

- `analysis.contracts` defines typed input, parameter, output, metadata, prerequisite, and execution-context contracts.
- `analysis.registry.OperationRegistry` stores actual versioned operation definitions. It is not a GUI callback registry or dynamic plugin loader.
- `signal_capabilities.SignalCapabilityRegistry` maps configured signal kinds to implemented view representations and registered compatible operations. It does not infer signal kind from experimental context.
- `ui.analysis_library` builds **Available** operation entries from `OperationRegistry`, uses the signal capability catalog for modality/display mappings, and appends explicitly informational Next milestone/Planned entries. Opening an available item routes to the existing workspace controls. An informational item has no execution route.
- `analysis.operations.OperationRunner` performs validation and the prepare → approve → execute lifecycle. Direct researcher actions are the explicit action for manual workflows; assistant proposals remain approval-gated.

The Analysis Library is a presentation and discovery layer. It does not define another scientific registry, run an analysis itself, or claim that an available operation meets every dataset prerequisite.

## Artifacts, projects, and pipelines

Project storage persists project profiles, typed execution history, pipeline revisions/run snapshots, and scientific payloads in project-owned artifact stores. Large arrays are kept outside JSON records. Source file identity/fingerprints have documented limits and are not a proof that all source contents remained unchanged. Reopening a project restores compatible records without rerunning an operation. See [project persistence](PROJECT_PERSISTENCE.md) and [scientific pipelines](SCIENTIFIC_PIPELINES.md).

Pipelines compose registered operations with explicit inputs and dependencies. Their nodes use existing contract validation, approval, execution, and artifact handling. They do not run arbitrary Python code or bypass operation approval.

## Assistant boundary

Provider adapters translate provider-neutral conversation/tool contracts. Local orchestration validates calls against a fixed allowlist. The scientific engine does not import provider SDKs. Providers may inspect permitted summaries or request proposal preparation; they cannot approve or execute operations, access raw recording arrays, alter metadata confidence, mutate artifacts, or run generated code. External context sharing requires consent. See [AI safety](AI_SAFETY.md) and [assistant design](../ASSISTANT_DESIGN.md).

## Planned architecture

Future epochs, additional event methods, external sorted-unit imports, population models, broader multimodal alignment, and generated analyses require their own typed contracts and validation. Explicit continuous-signal filtering is implemented as a registered operation with project-owned artifacts; filtering is not implied for other methods. Planned Analysis Library descriptions do not execute. A future method should be implemented once in the scientific engine and exposed through application interfaces by its contract rather than duplicated inside UI code.
