# NeuroScope AI — An extensible, AI-assisted computational neuroscience workspace

NeuroScope AI is a scientific workspace designed to explore, analyze, and interpret multimodal neurophysiological and behavioral data through reproducible computational methods, extensible analysis pipelines, and human-supervised AI assistance.

> **Project status:** NeuroScope AI is an actively developed research software prototype. Automated tests verify software behavior for defined fixtures and contracts; they do not establish biological validity, clinical suitability, numerical equivalence to external software, or model reliability.

## Why this project

Experimental neuroscience often brings together recordings with different shapes, sampling rates, units, event conventions, and timebases. Analysis scripts may also be scattered across languages or tied to one experiment. NeuroScope AI began from practical computational and experimental neuroscience work involving extracellular neural recordings and neurobehavioral analysis. Its longer-term goal is to support varied species, preparations, recording techniques, and behavioral paradigms without making generic algorithms depend on one experimental context.

The project is organized around four pillars:

- **Multimodal scientific exploration** — inspect configured neural, LFP, MUA, audio, and other numeric sources while preserving source-specific coordinates and metadata confidence.
- **Reproducible neurophysiological analysis** — run typed, validated operations with explicit inputs, parameters, limitations, and provenance.
- **Extensible computational pipelines** — compose registered operations into reusable, reviewable pipeline graphs.
- **Human-supervised AI assistance** — use an optional provider-independent assistant to inspect permitted context and prepare proposals that remain subject to researcher approval.

## What works in the current repository

The following functionality is present in the source tree and has automated test coverage:

- **Data loading and setup:** numeric NPY, CSV, TXT, classic MATLAB MAT, and numeric MATLAB v7.3/HDF5 data. The MATLAB setup wizard lists numeric variables and lets the researcher configure signal kind, channel orientation, sampling rate, units, and import selection. Numeric v7.3 sources support bounded lazy reads. MATLAB cells and structs are outside the supported numeric workflow.
- **Metadata and exploration:** confirmed, inferred, and unknown metadata remain distinct. Sampling rates, units, signal kinds, and acquisition origins are never silently invented. Dense traces use a visualization-only min/max envelope.
- **Multimodal visualization:** independently configured plots can show neural signals, LFP, MUA, audio oscillograms, spectrograms, calculated RMS/Hilbert envelopes, and explicitly associated imported envelopes. Relative-time navigation can link sources only when each rate is confirmed; each source's sample zero is used as its own navigation reference. This is not verified acquisition synchronization.
- **Neural analysis:** two intentionally distinct spike detectors, detector-aligned waveform extraction and summaries, per-channel ISI analysis, the MATLAB-derived `calcMUA` operation, and equal-weight averaging of compatible MUAtrace artifacts. The application does not sort events into neurons.
- **Continuous-signal filtering:** explicit high-pass, low-pass, band-pass, and notch filtering for confirmed continuous signal kinds and sampling rates. Researchers choose SciPy SOS parameters and causal or forward-backward zero-phase mode; results are separate project artifacts and derived signal sources. This is a digital signal-processing operation, not a universal preprocessing requirement.
- **Projects and provenance:** quick sessions, persistent project reopening, typed execution history, scientific artifacts, and reusable operation pipelines. Manual researcher actions run through their existing operation path; assistant proposals require an explicit approval action.
- **Analysis Library:** a discoverable catalogue derives available operations from registered contracts and modality capabilities. Planned entries are informational and cannot execute.
- **Assistant and literature:** optional OpenAI and local Ollama adapters; allowlisted read tools and typed, non-executing operation proposals; consent-aware online metadata search; local researcher-defined literature libraries and Knowledge Packs. Raw signal arrays are not sent as assistant context.
- **Appearance:** Dark, Dark contrast, and Light themes, configurable interface typography, and the existing floating assistant.

Some interfaces still need manual review on the researcher's Windows workstation, including mouse navigation and resizing at different display scales. Synthetic fixtures do not substitute for testing genuine MATLAB v7.3 recordings or real research workflows.

## Architecture at a glance

```mermaid
flowchart LR
    Files[Numeric files and configured sources] --> Ingest[Loaders and lazy HDF5 sources]
    Ingest --> Explore[Dataset profiles and signal explorer]
    Explore --> Access[Controlled data access]
    Access --> Registry[Typed operation and capability registries]
    Registry --> Runner[Validated prepare, approve, execute runner]
    Runner --> Results[Project history and scientific artifacts]
    Results --> Views[Scientific visualization and Analysis Library]
    Pipelines[Reusable pipeline definitions] --> Runner
    Assistant[Optional AI providers] --> Tools[Allowlisted, typed assistant tools]
    Tools --> Registry
```

The scientific engine does not depend on PySide6 or an AI provider. The desktop interface, provider adapters, and assistant orchestration call into existing typed scientific contracts rather than reimplementing algorithms. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for component responsibilities and [docs/AI_SAFETY.md](docs/AI_SAFETY.md) for trust boundaries.

## Install and run

Python 3.10 or newer is declared in `pyproject.toml`.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
neuroscope
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
neuroscope
```

The declared core dependencies include NumPy, SciPy, pandas, Matplotlib, PySide6, h5py, and Pydantic. Install optional integrations only when needed:

```powershell
python -m pip install -e ".[ai]"          # OpenAI adapter
python -m pip install -e ".[literature]"  # PDF text extraction with pypdf
```

OpenAI requires `OPENAI_API_KEY` and `NEUROSCOPE_OPENAI_MODEL` in the launching process environment. Never store credentials in project files. Ollama is installed and started separately; NeuroScope does not install it or download model weights. Both providers are optional, and scientific workflows can be used without them.

## First synthetic workflow

1. Start NeuroScope from the repository root with the command above.
2. Choose **Load** and open `examples/synthetic_neural_recording/demo_recording.mat`.
3. In the Dataset Setup Wizard, review the available numeric variables and configure the signal kind, orientation, rate, and units from the accompanying `metadata.json`. Confirm only values established by that documentation.
4. Explore the selected signal in **Signal & detections**. Use **Analysis Library** to inspect the registered detector contracts and prerequisites.
5. Choose a detector, set its explicit threshold, and click **Detect Spikes**. Open **Waveforms** or **ISIs** to inspect the compatible detection. For `calcMUA`, confirm the required metadata and review the operation warnings before running.

The demo dataset is synthetic and has a deterministic generator in `examples/synthetic_neural_recording/generate_dataset.py`. The data, generator configuration, seed, and ground-truth tables are kept distinct. The demo is not a research recording and its results are not biological validation.

## Screenshots

No verified public application screenshots are included yet. See [docs/screenshots/README.md](docs/screenshots/README.md) for the manual capture checklist. Add only genuine screenshots from the running application after confirming they contain no private recordings, credentials, personal paths, or sensitive project information.

## Scientific provenance

### calcMUA — method and implementation provenance

The calcMUA approach implemented in NeuroScope AI is based on a scientific method developed by Dr. Cecilia Herbert. Fiamma Liz Leites independently implemented this method in MATLAB as `calcmua_verFi.m`, using Herbert's algorithm as a methodological reference. NeuroScope AI provides a separate Python implementation based on Leites' MATLAB implementation.

The calculation is also used in a collaborative preprint coauthored by Herbert and Leites: Leites, F. L., Herbert, C. T., Boari, S., Cignoli, F. I., Mindlin, G. B., & Amador, A. (2026). *Low-dimensional neural dynamics underlying rhythmic vocal behavior in songbirds*. Preprint. [https://doi.org/10.64898/2026.03.28.715006](https://doi.org/10.64898/2026.03.28.715006). This preprint provides scientific context; it is not presented as publication of Herbert's original source code or as the first introduction of the method. This acknowledgment does not imply that Dr. Herbert authored, developed, contributed code to, or endorses NeuroScope AI. Numerical parity with MATLAB-generated reference outputs has not been established.

The original Python `spike_detection.py` reference implementation was authored by Fiamma Liz Leites. NeuroScope's signed-peak operation is a separate implementation based on that reference. Source-method attribution does not itself establish redistribution rights for reference materials.

## Validation and limits

Automated tests cover data validation, deterministic algorithms, operation contracts, approvals, persistence, provenance, synthetic ground-truth evaluation, GUI workflows, and assistant privacy/tool invariants. A passing software test is not an expert scientific review.

- MATLAB v7.3 support is tested with synthetic HDF5 fixtures; a genuine MATLAB-generated file has not been validated here.
- `calcMUA` has no established MATLAB numerical-parity result.
- Synthetic detection/evaluation does not estimate biological performance.
- Relative-time linking is a navigation convenience; a shared acquisition origin or cross-modal alignment is not verified.
- PSTH, LFP extraction, general acoustic/behavioral feature analysis, sorted-unit import, advanced population analyses, OCR/vector RAG, and AI-generated analysis code are not implemented. Filtering is implemented for explicitly selected continuous signals; it is not applied to discrete event timestamps.
- Provider adapters have deterministic mock coverage. This does not establish live-model reliability. Provider outputs can be wrong.
- Public scientific scope, architecture, validation boundaries, and plans are documented in [`ROADMAP.md`](ROADMAP.md), [`docs/VISION.md`](docs/VISION.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/SCIENTIFIC_VALIDATION.md`](docs/SCIENTIFIC_VALIDATION.md), and [`docs/AI_SAFETY.md`](docs/AI_SAFETY.md).

## Tests and code checks

From an activated project environment, run:

```powershell
python -m pytest -q -p no:cacheprovider
python -m ruff check --no-cache .
git diff --check
```

Tests use deterministic synthetic fixtures and fake providers by default; no API credentials or live external model calls are needed. The Matplotlib/Qt high-DPI deprecation warnings are compatibility debt and do not indicate scientific validation.

## Licensing

The root MIT license applies only to NeuroScope-owned material by Fiamma Liz Leites. Third-party or collaborator-owned materials are not automatically covered by it and remain subject to their own terms. Preserve their notices and review file-level provenance before redistribution. A project license does not replace dependency obligations; review PySide6's applicable LGPL/GPL or commercial terms before bundling or distributing the application.
