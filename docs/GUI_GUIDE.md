# Desktop GUI guide

## Workspace layout

The left sidebar contains dataset metadata and channel visibility followed by controls for the currently selected workspace tab. Drag the vertical splitter to resize the sidebar and work area. Use **Hide controls** / **Show controls** to intentionally collapse or restore it. The control pages scroll independently when their contents are taller than the window.

The workspace tabs contain the signal and detection view, waveforms, ISIs, MUAtrace, pipelines, and literature. Selecting a workspace tab selects the matching control page. Existing parameter and selection values remain in their widgets when changing tabs.

The Research assistant is a separate resizable lower pane. **Hide assistant** collapses it without clearing its conversation or provider settings. Scientific workflows remain usable when the assistant is offline.

## Signal exploration

For a multichannel dataset, use **Displayed channels** to select the channels to plot. Channel numbers are the original zero-based indices. The signal plots use a scrollable canvas with a minimum height per visible channel. Dense traces may use a display-only min/max envelope; zooming requests a bounded render for the newly visible original sample interval. This representation never feeds scientific operations.

X-axis synchronization is initially off. With it off, zoom and pan can explore one channel at a time. The latest channel viewport is also the active sample interval used when preparing the selected-channel detector operation. With **Synchronize X axes** enabled, a zoom or pan applies to every displayed channel. Use the toolbar's Home control to restore the full recording. The axis is in seconds only when sampling rate is confirmed; otherwise it is in original sample indices. No acquisition time origin is asserted.

## Approved analysis workflow

1. Select the results tab and configure its controls.
2. Select **Prepare** to validate the typed operation request.
3. Read the parameters, metadata status, warnings, and limitations in the review panel.
4. Select **Approve & Run** and confirm the exact reviewed request.
5. The approved computation runs outside the GUI thread. On success, the matching result tab opens and its selectors refresh. Failures are shown in the operation status and do not display an older result as if it were new.

Waveform windows can be entered in samples or milliseconds. Milliseconds are available only when the dataset's sampling rate is confirmed. Conversion uses nearest-sample, half-up rounding for nonnegative values: `floor(milliseconds * sampling_rate_hz / 1000 + 0.5)`. The review panel records the resulting pre/post sample counts; the scientific operation still receives integer sample counts. Waveform snippets remain aligned to the detector sample and boundary-excluded events are reported.

Detection, waveform, ISI, and calcMUA results open in their corresponding result tab after a successful interactive run. MUA averages also open in MUAtrace. Pipeline nodes retain the pipeline workspace and report their run status; a pipeline does not repeatedly switch result tabs. Reopening an existing artifact remains available from the result controls and does not rerun its operation.

## Quick sessions and persistent projects

Loading a dataset starts a temporary, project-backed quick session. It uses the normal operation runner, explicit approval gate, execution history, and project-owned artifact stores. It does not copy the source recording into the temporary store. The project label identifies the session as unsaved.

Choose **Save session as project** and a parent folder/name to copy the complete session store into a new project. Existing destinations are refused; the source session stays active until the copied project has been validated. The source recording remains at its original location. Closing a quick session with results or local project-library changes asks whether to save it, discard it, or cancel closing. Persistent projects continue to open through **Open project**.

## Provider controls

The assistant shows only controls for the selected provider. Ollama displays its endpoint and local model selection. OpenAI displays configuration guidance and connection state; API keys remain in the launching process environment and are never displayed. Provider requests and scientific execution run outside the GUI thread. An offline or unavailable provider does not disable local scientific operations.

## Manual acceptance checklist

Automated GUI tests use deterministic synthetic data and do not establish biological validity. Before relying on a Windows workstation, manually check:

1. Load a synthetic 1-, 4-, and 16-channel recording. Restore the app to a half-screen size; resize and hide/restore the controls and assistant panes.
2. Select a subset of channels. Verify the scrollable plot shows the original channel numbers and that unknown sampling rate produces a sample-index axis.
3. Zoom and pan a single channel with synchronization off; verify other channel viewports stay put. Enable synchronization and verify all displayed channels follow the same interval. Use Home to reset.
4. Prepare and explicitly approve a detector operation. Confirm the event table and signal overlays update. Then extract waveforms and run ISI/calcMUA; verify each successful interactive result opens in its result tab. Reopen a saved artifact without rerunning.
5. Run an approved analysis in a quick session, save it as a project, reopen that project, and verify execution history and artifacts remain available. Close a second unsaved session and check both save and discard choices.
6. Repeat with any real recording only under the researcher's normal data-handling procedures. Confirm metadata and channel orientation explicitly. Automated synthetic checks are not a substitute for reviewing scientific outputs or validating the method on biological data.

Launch on Windows from the repository root after installing the declared development dependencies:

```powershell
.venv\Scripts\neuroscope.exe
```

