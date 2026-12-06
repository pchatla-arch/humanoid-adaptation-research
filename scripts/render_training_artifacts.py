#!/usr/bin/env python3
"""Render captured *completed* training stages from raw TensorBoard scalar events.

Run in a separate CPU Python environment with tensorboard and matplotlib.
Never changes the artifact checkout or loads model weights.
"""
import argparse, csv, hashlib, json, re
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def checked(root, inv, path):
    key = path.relative_to(root).as_posix()
    record = inv.get(key)
    if record is None or not path.is_file():
        raise ValueError(f"missing captured file: {key}")
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"checksum mismatch: {key}")


def export(root, out):
    meta = json.loads((root / "capture_manifest.json").read_text())
    inv = meta["files"]
    out.mkdir(parents=True, exist_ok=False)
    audit = {"capture_utc": meta["captured_utc"], "kind": meta["kind"],
             "source_checkout": meta["source_checkout_at_snapshot"],
             "complete_stages": [], "excluded_stages": []}
    for stage in sorted((root / "logs").glob("*")):
        if not stage.is_dir() or not stage.name.startswith(("finetune_dr_", "memory_dr_")):
            continue
        try:
            manifest = stage / "manifest.json"
            saved = root / "checkpoints" / stage.name
            saved_manifest = saved / "manifest.json"
            for p in (manifest, saved_manifest):
                checked(root, inv, p)
            m = json.loads(manifest.read_text())
            if m != json.loads(saved_manifest.read_text()):
                raise ValueError("stage/published manifest differs")
            target = int(m["num_timesteps"])
            finals = sorted(p for p in saved.iterdir()
                            if p.is_dir() and p.name.isdigit()
                            and (p / "commit_success.txt").is_file())
            if not finals or int(finals[-1].name) < target:
                raise ValueError("no committed checkpoint reaches target timesteps")
            final = finals[-1]
            for p in final.rglob("*"):
                if p.is_file():
                    checked(root, inv, p)
            events = sorted(stage.rglob("events.out.tfevents*"))
            if not events:
                raise ValueError("no TensorBoard event file")
            for p in events:
                checked(root, inv, p)
            # An independent training run is one event directory; don't combine restarts silently.
            runs = {p.parent for p in events}
            if len(runs) != 1:
                raise ValueError("multiple event directories: review restart semantics")
            acc = EventAccumulator(str(next(iter(runs))), size_guidance={"scalars": 0, "tensors": 0})
            acc.Reload()
            tags = sorted(acc.Tags().get("scalars", []))
            if not tags:
                raise ValueError("no scalar tags; inspect event format")
            rows = []
            for tag in tags:
                for v in acc.Scalars(tag):
                    rows.append((tag, int(v.step), float(v.wall_time), float(v.value)))
            if not rows:
                raise ValueError("no scalar records")
            dest = out / stage.name
            dest.mkdir()
            with (dest / "scalars.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["tag", "step", "wall_time", "value"])
                w.writerows(rows)
            grouped = defaultdict(list)
            for tag, step, wall, value in rows:
                grouped[tag].append((step, wall, value))
            plotted = []
            for i, (tag, points) in enumerate(sorted(grouped.items())):
                points.sort(key=lambda x: (x[0], x[1]))
                fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
                ax.plot([p[0] for p in points], [p[2] for p in points], lw=1.4)
                ax.set(title=f"{stage.name}: {tag}", xlabel="Logged training step", ylabel=tag)
                ax.grid(alpha=.22)
                path = f"{i:03d}_{re.sub('[^a-zA-Z0-9_]+', '_', tag)[:80]}"
                fig.savefig(dest / (path + ".png"), dpi=160)
                fig.savefig(dest / (path + ".pdf"))
                plt.close(fig)
                plotted.append(tag)
            audit["complete_stages"].append({"stage": stage.name, "seed": m.get("seed"),
                "target_timesteps": target, "final_checkpoint_step": int(final.name),
                "events": [str(p.relative_to(root)) for p in events],
                "scalar_records": len(rows), "tags": plotted,
                "status": "artifact completeness checked; not independent performance validation"})
        except (ValueError, KeyError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            audit["excluded_stages"].append({"stage": stage.name, "reason": str(exc)})
    (out / "render_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"complete": len(audit["complete_stages"]),
                      "excluded": len(audit["excluded_stages"]), "out": str(out)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_root", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    export(a.capture_root.resolve(), a.out.resolve())
