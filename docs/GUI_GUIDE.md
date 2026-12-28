# Desktop GUI guide

## Workspace layout

The left sidebar contains dataset metadata, channel visibility, detector controls, and contextual links. Waveform, ISI, and MUAtrace settings live in their corresponding workspace tabs beside the result views. Drag the vertical splitter to resize the sidebar and work area. Use **Hide controls** / **Show controls** to intentionally collapse or restore it. Long workspace pages scroll independently.

The workspace tabs contain the signal and detection view, waveforms, ISIs, MUAtrace, pipelines, and literature. Selecting a workspace tab selects the matching control page. Existing parameter and selection values remain in their widgets when changing tabs.

Use the **Focus visualization** button to hide the dataset explorer and project details. Press **Escape** or click **Exit focus mode** to restore the previous explorer visibility. The active tab, channel selection, and current view remain in place.

The scientific workspace fills the space to the right of the sidebar. Its active visualization tab expands with the window. Operation details are available through **Inspect details…** and do not reserve plot space. An assistant proposal is reviewed in the assistant panel and still requires explicit researcher approval.

The dataset explorer shows the active variable, rate status and units in a compact summary. Choose **Properties…** to inspect complete dimensions, data type, channel and sample counts, validation status, and metadata. The displayed-channel selector uses a compact grid with scrolling when needed. The controls below it remain available for the selected analysis tab.

The Research assistant opens in a floating, non-modal window from the **Research Assistant** button near the workspace's bottom-right corner. It can be moved, resized, minimized, or closed while the scientific workspace remains interactive. Closing it hides the existing window; reopening preserves the conversation, provider, profile, and pending proposal state. Provider/model, Ollama endpoint, and scientific profile controls are grouped under **Assistant settings**. Scientific workflows remain usable when the assistant is offline.

## Signal exploration

### MATLAB Dataset Setup Wizard

Loading a MATLAB file opens a table of numeric variables, their shapes and data types. Select the variables to configure, choose the channel axis for each 2D array, and select which variable to open first. Configured variables remain visible in the compact dataset explorer, grouped by modality. Double-click a variable to open it without reopening the setup wizard. **Configured variables…** remains available as an alternate selector. The workspace still displays one active array at a time. The selection list is held in memory and can be recreated by loading the file again.

Signal type suggestions come from variable names or available file attributes. Review the type, rate and units against the recording documentation, then check **Confirm metadata** for values you can verify. Blank rates and units remain unknown. Unconfirmed suggestions are marked inferred and cannot supply a confirmed timebase. Numeric arrays with unsupported dimensions are shown without an import option. Cells, structs and character arrays are excluded.

The synthetic demo at `examples/synthetic_neural_recording/demo_recording.mat` contains neural, LFP, audio and MUA arrays. Its accompanying metadata documents rates and units for manual confirmation. Select a configured variable and choose **Add to plots** to append an independent subplot without changing the active analysis source. Use **Remove plot** on a displayed subplot to remove only its view; the source remains registered for this session. Each plot retains its own selected channel and viewport. Sampling rate, signal kind and units remain attached to their configured variable with their existing confirmed, inferred or unknown status. A confirmed rate labels time relative to that stream's sample zero; no acquisition origin is asserted.

The signal canvas can display ordinary traces from multiple configured variables at once. The active dataset's existing channel views remain the analysis target; adding, hiding, changing the channel of, or removing another subplot does not retarget an analysis. **Synchronize X axes** applies only to channels of the active analysis source. Added plots navigate independently, so different modalities are not aligned by sample index. The synthetic demo's metadata describes a shared synthetic zero-time origin, but the current application does not use that description to claim synchronized acquisition timing. Spectrograms, calculated or associated envelopes, shared cross-modal navigation, and saved subplot layouts are not implemented in this milestone.

For a multichannel dataset, use **Displayed channels** to select the channels to plot. Channel numbers are the original zero-based indices. The signal plots use a scrollable canvas with a minimum height per visible channel. Dense traces may use a display-only min/max envelope; zooming requests a bounded render for the newly visible original sample interval. This representation never feeds scientific operations. If sampling rate is unknown, use **Confirm rate…** to enter a value established by the recording documentation. The application never infers a rate; without confirmation, scientific windows and readouts remain in samples.

X-axis synchronization is initially off. With it off, active-source channels can be explored independently. With **Synchronize X axes** enabled, navigation applies to every displayed channel of the active analysis source; added modality plots retain independent viewports. On a signal plot, the mouse wheel zooms horizontally around the pointer at about 1.2× per notch; **Ctrl + wheel** zooms vertically and **Shift + wheel** scrolls horizontally. High-resolution wheel input is normalized, and each event is bounded to avoid a sudden extreme jump. Middle-button drag pans horizontally. The toolbar also provides rectangle zoom, pan, history and Home; Home restores the full-recording viewport. Press **Escape** to cancel an armed interval selection or active plot gesture. These bindings apply over the plot; normal wheel scrolling remains available elsewhere in the window. Viewport navigation is separate from the optional analysis interval. To create an analysis interval, drag over the signal after enabling **Select interval**; it is stored as the original-sample half-open range `[start, stop)`. **Clear interval** removes it. A selected interval is used for detector and calcMUA preparation; when none is selected, those operations retain the current visible viewport behavior. Moving the cursor or changing display visibility does not change a saved result. The axis is in seconds only when sampling rate is confirmed; otherwise it is in original sample indices. No acquisition time origin is asserted.

Hover over a trace to read its original sample and value. **Snap to nearest detected spike** selects the closest event on that channel within the visible viewport; ties resolve to the earlier sample. Click a trace to hold the cursor selection. The optional waveform inspector shows a bounded signal segment around the cursor. It does not filter, normalize, or save data.

## Manual analysis and assistant approval

Clicking **Detect Spikes** is the researcher's authorization for that manual detection. It runs immediately in a worker, stores a successful typed execution record, and preserves earlier detections. No separate preparation or approval action is required. Manual waveform and ISI displays are derived from the latest successful detection compatible with the selected channel; changing display controls does not create another execution record.

Spike detection offers channel, detector, and numerical threshold controls. A draggable threshold line synchronizes with the detector's native parameter. The negative detector uses its median-centered MAD multiplier; the signed-peak detector uses its signed absolute threshold or its own uncentered noise multiplier. These estimator conventions are distinct. An optional bounded preview is not a stored detection. Neither detector currently implements a refractory-period rule.

The Waveforms workspace defaults to the latest compatible detection for its selected channel. Set the display count, pre/post-event window, and sample or millisecond units; choose individual traces, their mean, and optional population standard deviation. The view refreshes automatically. When the display count is smaller than the available events, a fixed-seed subset is used. Complete windows are extracted around the original detector sample; recording-boundary events are excluded without truncation or padding. Millisecond windows require a confirmed rate and use nearest-sample, half-up rounding. These display-only reads do not rerun detection or create a waveform artifact.

The ISIs workspace defaults to the latest compatible detection for its selected channel and recalculates the histogram as controls change. It uses all detected events from that channel, independent of the waveform display subset and current signal viewport; positive and negative event groups are shown separately. Configure bin width, an optional display maximum, and logarithmic count scaling. Times are shown only with confirmed sampling rate; otherwise intervals remain in samples. Intervals do not cross detector results; the application does not infer acquisition discontinuities within a single supplied detection interval.

Assistant-proposed scientific operations remain proposals until a researcher uses the assistant's explicit approval action. Manual button clicks do not approve an assistant proposal. Pipeline nodes retain their existing review and approval workflow.

In MUAtrace, confirm continuous raw voltage and the documented sampling rate if requested. Select calculation channels, or use **Use Signal Explorer**, set the parameters and click **Calculate MUA**. Each channel runs independently in a worker and creates a project artifact and execution record. A selected analysis interval is used when present; otherwise the current viewport is used. The selected interval is materialized for calculation, so large intervals can require substantial memory and time.

`stdmin` is a signed multiplier of the uncentered median absolute amplitude divided by 0.6745. Its sign selects peak polarity. The Gaussian KDE bandwidth is in seconds and must be positive. Relative mode produces a density in s⁻¹; count-scaled mode produces events s⁻¹. `num_points` is a positive source parameter retained for provenance; the output uses the selected sample grid. The initial UI values are editable examples, not universal scientific defaults. No filtering is performed.

Expand **Choose visible traces and averaging inputs** to change visibility or explicitly select traces for **Calculate Average**. Averaging requires compatible grids, parameters and confirmed source metadata, including units and preprocessing. It rejects nonfinite traces. Display changes do not recalculate results. Results are stored in the active project or quick session. Use **Save session as project** to retain a quick session, **Export CSV** for complete visible traces, or **Export figure** for the displayed SVG/PDF view. Exports refuse to overwrite existing files.

Detection, waveform, ISI, and calcMUA results open in their corresponding result tab after a successful interactive run. MUA averages also open in MUAtrace. Pipeline nodes retain the pipeline workspace and report their run status; a pipeline does not repeatedly switch result tabs. Reopening an existing artifact remains available from the result controls and does not rerun its operation.

## MUAtrace inspection and variable metadata

Use **Edit variable metadata** to review the active variable's signal type, rate, units, filtering description and orientation. Confirmation belongs to that variable. Save the quick session as a project to retain its profiles. When reconnecting the same unchanged MAT source, the wizard restores saved values and their confirmation states; changed sources require a new review. Editing metadata invalidates previews and leaves historical execution snapshots unchanged.

After calculating MUA, choose an individual result from the plot selector to see its source signal and the corresponding density below it. The red markers are the events recorded by calcMUA itself. Toggle markers, threshold and temporal synchronization independently. The plot toolbar provides zoom, pan, history, reset and export. Zoomed views read the selected sample window at original resolution when it fits the display. Choose the all-traces view for the overview; averages show their contributing channels in provenance and do not substitute an individual raw channel.

## Quick sessions and persistent projects

Loading a dataset starts a temporary, project-backed quick session. It uses the normal operation runner, execution history, and project-owned artifact stores. It does not copy the source recording into the temporary store. The project label identifies the session as unsaved.

Choose **Save session as project** and a parent folder/name to copy the complete session store into a new project. Existing destinations are refused; the source session stays active until the copied project has been validated. The source recording remains at its original location. Closing a quick session with results or local project-library changes asks whether to save it, discard it, or cancel closing. Persistent projects continue to open through **Open project**.

## Provider controls

The floating assistant shows compact provider connection and current dataset/project context indicators. Expand **Assistant settings** to change provider or scientific profile. Ollama displays its endpoint and local model selection. OpenAI displays configuration guidance and connection state; API keys remain in the launching process environment and are never displayed. Provider requests and scientific execution run outside the GUI thread. An offline or unavailable provider does not disable local scientific operations.

## Manual acceptance checklist

Automated GUI tests use deterministic synthetic data and do not establish biological validity. Before relying on a Windows workstation, manually check:

1. Load a synthetic 1-, 4-, and 16-channel recording. Restore the app to a half-screen size; resize and hide/restore the controls and verify the active visualization expands into the available workspace.
2. Select a subset of channels. Verify the scrollable plot shows the original channel numbers and that unknown sampling rate produces a sample-index axis.
3. Zoom progressively with repeated wheel notches around different cursor positions, reverse the zoom, use Ctrl+wheel for vertical zoom, Shift+wheel for horizontal scrolling, and middle-drag to pan. Verify synchronization off keeps other channel viewports still; enable synchronization and verify all displayed channels follow the same physical-time interval. Use Home to reset. Drag-select a shorter analysis interval, change the viewport, and confirm the selected interval remains fixed.
4. Move the cursor across samples on one channel; verify the original-sample readout, optional nearest-event snap, and waveform inspector update. Confirm cursor movement itself changes no saved result; changing to another channel or analysis interval invalidates a prepared request when that input is bound to the request.
5. Confirm the demo's documented 30,000 Hz sampling rate explicitly. Drag the threshold line and confirm the numeric control follows it. Click **Detect Spikes** and verify the event count and provenance are recorded without an additional approval dialog. Open Waveforms; change channel, count, and windows and verify the plot refreshes without a new detector execution. Open ISIs and verify its histogram uses the full selected channel detection, independently of waveform count.
6. Change waveform windows to milliseconds and back to samples; confirm conversion is available only while a sampling rate is confirmed. Verify recording-boundary events are excluded from the waveform view and that unknown-rate axes remain sample-based. For MUA, verify that an interval and confirmed sampling rate are required and that changing display channels does not change saved calculation-channel selection.
7. Open the floating assistant, move/resize/minimize/close it, interact with workspace tabs while it is open, then reopen and verify conversation and provider settings remain. Prepare a proposal and confirm it does not run until the trusted approval action is selected.
8. Run an approved analysis in a quick session, save it as a project, reopen that project, and verify execution history and artifacts remain available. Close a second unsaved session and check both save and discard choices.
9. Repeat with any real recording only under the researcher's normal data-handling procedures. Confirm metadata and channel orientation explicitly. Automated synthetic checks are not a substitute for reviewing scientific outputs or validating the method on biological data.

Launch on Windows from the repository root after installing the declared development dependencies:

```powershell
.venv\Scripts\neuroscope.exe
```

The test suite currently reports Matplotlib's Qt `AA_UseHighDpiPixmaps` deprecation warning. This is tracked as compatibility maintenance and does not establish scientific validation of the plots.

