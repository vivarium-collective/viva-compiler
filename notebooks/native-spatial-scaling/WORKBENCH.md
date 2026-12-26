# Inspect the native closed discovery investigation in Workbench

This is the same 151 executions in notebook 08. No simulations are re-run. The seven NPZ chunks contain verified 32×32 block means of the final three chemical fields, for all 151 run IDs. Their source snapshot digests are checked against runs.json.gz. Only original scalar trajectories and explicit final previews are exported; independent empirical validation and full time-resolved spatial histories are not claimed.

Using the companion Workbench recorded-import branch and its normal dependencies:

```bash
python export_workbench.py --out native-recorded.json.gz
python -m vivarium_workbench.lib.recorded_investigation native-recorded.json.gz native-workspace
vwb serve --workspace native-workspace
vwb mcp --workspace native-workspace
vivarium-workbench-publish --workspace native-workspace --out site --relative
python -m http.server 8765 -d site
```

Select the investigation and either cycle study. All 151 original record IDs, scalar samples, execution/model/plan IDs, source authority, experiment predictions, evaluation and synthesis are available. In the study Visualizations view use recorded-evidence for run selection and final previews. Call `orient` on MCP, then `study_results`, `fetch_results`, and `fetch_frames`. The archived cycle is not a resumable Workbench engine state. Hosted viva-mcp optionally exposes this same snapshot using its existing MCP Apps flipbook; do not expose private workspaces. Native live replay, compose-api deployment and a public HTTPS connector are follow-up work.
