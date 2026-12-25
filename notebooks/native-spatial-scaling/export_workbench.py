"""Export the recorded native discovery campaign to Workbench interchange v1.

Run after investigation.py, or from published-discovery/ (all 151 scalar
histories and receipts). --evidence-root points to the raw run artifact tree
to export a 32x32 final-field preview for EVERY run; otherwise the content-addressed
published preview cache is used (or the three published selections). No reconstruction of missing data.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def build_bundle(published: Path, evidence_root: Path | None = None):
    investigation = json.loads((published / "investigation.json").read_text())
    records = json.load(gzip.open(published / "runs.json.gz", "rt"))
    assert len(records) == investigation["actual_runs"]
    by_id = {r["record_id"]: r for r in records}
    assert len(by_id) == len(records)
    selected = {}
    previews_path = published / "spatial-previews.npz"
    videos_path = published / "video-metadata.json"
    if previews_path.exists() and videos_path.exists():
        metadata = json.loads(videos_path.read_text())
        with np.load(previews_path, allow_pickle=False) as previews:
            for index, item in enumerate(metadata):
                record = by_id[item["record_id"]]
                if record["execution_id"] != item["execution_id"]:
                    raise ValueError("Published preview identity mismatch")
                selected[record["record_id"]] = previews[f"fields{index}"].copy()
    # Cache already-verified block averages so the published campaign can be
    # inspected without shipping 151 original native binary snapshots.
    cached = {}
    for cache in sorted(published.glob("workbench-previews-*.npz")):
        with np.load(cache, allow_pickle=False) as payload:
            for rid, digest, field in zip(payload["ids"], payload["source_sha256"], payload["fields"], strict=True):
                if rid not in by_id or str(digest) != by_id[str(rid)]["snapshots"]["fields"]["sha256"]:
                    raise ValueError("Published cache source identity mismatch")
                if rid in cached or field.shape != (3,32,32) or not np.isfinite(field).all():
                    raise ValueError("Duplicate or invalid preview cache")
                cached[str(rid)] = field.copy()
    studies = []
    inv = "native-spatial-discovery"
    for cycle in investigation["cycles"]:
        versions = cycle["model_versions"]
        base = list(versions.values())[0]
        model = base["composite"]
        cycle_id = cycle["id"]
        studies.append({
            "schema_version": 3, "name": cycle_id,
            "title": "Catalyst–substrate colocalization" if cycle_id == "cycle-1" else "Downstream catalyst contribution",
            "question": cycle["question"]["question"], "description": "Recorded native execution; synthetic reduced-unit study; no empirical validation.",
            "status": "completed", "execution_status": "completed",
            "baseline": [{"name": "recorded-model", "composite": model, "params": base["params"]}],
            "variants": [{"name": name, "base_composite": "recorded-model", "parameter_overrides": ver["params"]}
                         for name, ver in versions.items()],
            "outputs": ["conversion", "alignment1", "alignment2", "relative_mass_error"],
            "emitter": "sqlite", "conclusions": cycle["synthesis"]["explanation"]["claim"],
            "recorded_evidence_cycle": cycle_id,
        })
    runs = []
    for r in records:
        cycle_id, batch = r["batch"].split("/")
        params = {**r["initial_state"], **r["intervention"], **r["replicate"]}
        samples = [{"step": int(t["ticks"]), "time": t["ticks"],
                    "state": {k:v for k,v in t.items() if k!="ticks"}} for t in r["trajectory"]]
        # End-point-only metrics are placed only at the actual final tick.
        samples[-1]["state"].update(r["measurements"])
        field_preview = None
        fields = None
        if evidence_root is not None:
            source = (evidence_root / r["artifact_relative"] / "snapshot-fields.bin").resolve()
            if not source.is_relative_to(evidence_root.resolve()):
                raise ValueError("Evidence path escapes artifact root")
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != r["snapshots"]["fields"]["sha256"]:
                raise ValueError(f"Snapshot digest mismatch {r['record_id']}")
            n = params["grid"]
            fields = np.frombuffer(raw, dtype="<f8").reshape(3,n,n)
        elif r["record_id"] in cached:
            fields = cached[r["record_id"]]
        elif r["record_id"] in selected:
            fields = selected[r["record_id"]]
        if fields is not None:
            n = fields.shape[1]
            if n < 32 or n % 32 or fields.shape != (3,n,n):
                raise ValueError("Expected 32-divisible three-species grid")
            field_preview = fields.reshape(3,32,n//32,32,n//32).mean(axis=(2,4)).astype("float32")
            samples[-1]["state"]["preview"] = {
                f"field_{name}": field_preview[i].tolist() for i,name in enumerate("ABC")
            }
        provenance = {key:r[key] for key in ("spec_id","model","execution_id","plan_id","realization_id",
                                             "receipt_sha256","trajectory_sha256","snapshots","prediction_refs",
                                             "transfer_metrics","bind_seconds","execute_seconds","batch","role")}
        provenance.update({"authority":r["source_authority"],"measurements":r["measurements"],
                           "spatial": {"kind":"final-block-average","shape":[32,32],"source_shape":[params["grid"]]*2,
                                       "units":"reduced concentration","tick":samples[-1]["step"]} if field_preview is not None else None})
        runs.append({"run_id":r["record_id"],"study":cycle_id,"model": "spatial-native-cascade",
                     "label":f"{batch} | gains {params['gain']},{params['gain2']} | D={params['diffusion']} | k2={params['rate2']} | seed {params['seed']}",
                     "params":params,"samples":samples,"provenance":provenance})
    return {"format":"viva-recorded-investigation/v1","workspace":inv,
            "investigation":{"name":inv,"title":"Native spatial discovery","question":investigation["cycles"][0]["question"]["question"],
                             "description":investigation["scope"],"status":"completed","members":[x["name"] for x in studies]},
            "scope":investigation["scope"],"source":investigation["source_pins"],"studies":studies,
            "cycles":investigation["cycles"],"runs":runs}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--published",type=Path,default=Path(__file__).parent/"published-discovery")
    p.add_argument("--evidence-root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--write-preview-cache",type=Path,help="Write per-batch NPZ chunks; requires raw verified evidence")
    a=p.parse_args()
    data=build_bundle(a.published,a.evidence_root)
    if a.write_preview_cache:
        if a.evidence_root is None:
            p.error("--write-preview-cache requires --evidence-root")
        a.write_preview_cache.mkdir(parents=True,exist_ok=True)
        for i in range(0,len(data["runs"]),25):
            group=data["runs"][i:i+25]
            np.savez_compressed(a.write_preview_cache/f"workbench-previews-{i//25:02d}.npz",
                ids=np.array([r["run_id"] for r in group]),
                source_sha256=np.array([r["provenance"]["snapshots"]["fields"]["sha256"] for r in group]),
                fields=np.array([[r["samples"][-1]["state"]["preview"][f"field_{name}"] for name in "ABC"]
                                 for r in group],dtype="float32"))
    with gzip.open(a.out,"wt",encoding="utf-8") as f:
        json.dump(data,f,separators=(",",":"),allow_nan=False)
    print(f"{len(data['runs'])} original runs in {a.out}")
if __name__=="__main__": main()
