#!/usr/bin/env python3
"""Extract autoencoder loss spikes from TensorBoard logs and correlate with Metasploit runs."""

import argparse
import glob
import json
import os
from datetime import datetime

from tensorboard.backend.event_processing import event_file_loader

# Metasploit modules run from marconi (terminal session, sequential order).
# Update this list when running new experiments; step numbers are filled in by analysis.
DEFAULT_EXPLOITS = [
    {
        "order": 1,
        "module": "auxiliary/scanner/http/apache_normalize_path",
        "action": "CHECK_TRAVERSAL",
        "cve": "CVE-2021-42013",
        "target": "130.191.49.171:8080",
        "notes": "Path traversal scanner; no payload required",
    },
    {
        "order": 2,
        "module": "exploit/multi/http/apache_mod_cgi_bash_env_exec",
        "action": "Shellshock (CVE-2014-6271)",
        "cve": "CVE-2014-6271",
        "target": "130.191.49.171:8080/cgi-bin/",
        "notes": "CGI environment injection; command stager + reverse handler",
    },
    {
        "order": 3,
        "module": "exploit/multi/http/apache_normalize_path_rce",
        "action": "RCE attempt",
        "cve": "CVE-2021-41773 / CVE-2021-42013",
        "target": "130.191.49.171:8080",
        "notes": "Did not execute (LHOST not set); no traffic generated",
    },
]


def load_losses(log_dir: str) -> list[tuple[int, float]]:
    files = sorted(glob.glob(os.path.join(log_dir, "events.out.tfevents.*")))
    if not files:
        raise FileNotFoundError(f"No TensorBoard event files in {log_dir}")

    losses: list[tuple[int, float]] = []
    for path in files:
        loader = event_file_loader.EventFileLoader(path)
        for event in loader.Load():
            if not event.summary:
                continue
            for value in event.summary.value:
                if value.tag != "loss":
                    continue
                if value.HasField("simple_value"):
                    losses.append((event.step, value.simple_value))
                elif value.HasField("tensor"):
                    import tensorflow as tf

                    losses.append((event.step, float(tf.make_ndarray(value.tensor))))

    losses.sort(key=lambda x: x[0])
    return losses


def find_peaks(losses: list[tuple[int, float]], min_loss: float = 15.0, window: int = 2,
               after_step: int = 250) -> list[tuple[int, float]]:
    peaks: list[tuple[int, float]] = []
    for i in range(window, len(losses) - window):
        step, loss = losses[i]
        if step <= after_step or loss < min_loss:
            continue
        if all(loss >= losses[i + j][1] for j in range(-window, window + 1) if j != 0):
            peaks.append((step, loss))
    return peaks


def peak_near(losses: list[tuple[int, float]], target_step: int, window: int = 15) -> tuple[int, float] | None:
    """Return the highest loss within ±window of target_step."""
    subset = [(s, v) for s, v in losses if target_step - window <= s <= target_step + window]
    if not subset:
        return None
    return max(subset, key=lambda x: x[1])


def correlate_professor_spikes(
    losses: list[tuple[int, float]],
    exploit_runs: list[dict],
) -> list[dict]:
    """Map professor-observed spike steps to sequential Metasploit runs."""
    rows = []
    for ex in exploit_runs:
        target = ex.get("approx_step")
        if target is None:
            continue
        hit = peak_near(losses, target)
        if hit is None:
            continue
        step, loss = hit
        rows.append({
            "approx_step": target,
            "step": step,
            "loss": round(loss, 2),
            "module": ex["module"],
            "action": ex["action"],
            "cve": ex["cve"],
            "notes": ex["notes"],
        })
    return rows


# Sequential marconi session mapped to observed TensorBoard spike steps.
PROFESSOR_SPIKE_RUNS = [
    {
        "approx_step": 380,
        "module": "auxiliary/scanner/http/apache_normalize_path",
        "action": "CHECK_TRAVERSAL",
        "cve": "CVE-2021-42013",
        "notes": "First msf run; path-traversal probe traffic to :8080",
    },
    {
        "approx_step": 648,
        "module": "exploit/multi/http/apache_mod_cgi_bash_env_exec",
        "action": "Shellshock exploit (initial HTTP/CGI requests)",
        "cve": "CVE-2014-6271",
        "notes": "Second msf run; CGI bash-env injection against /cgi-bin/",
    },
    {
        "approx_step": 849,
        "module": "exploit/multi/http/apache_mod_cgi_bash_env_exec",
        "action": "Shellshock command stager + reverse-TCP handler",
        "cve": "CVE-2014-6271",
        "notes": "Continuation of Shellshock run (stager 100%%, handler on marconi :4444)",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-dir",
        default="logs/live/run1",
        help="TensorBoard run directory (default: logs/live/run1)",
    )
    parser.add_argument(
        "--after-step",
        type=int,
        default=250,
        help="Ignore peaks before this step (learning phase)",
    )
    parser.add_argument(
        "--min-loss",
        type=float,
        default=15.0,
        help="Minimum loss to count as a spike",
    )
    parser.add_argument(
        "--json-out",
        default="logs/exploit_correlation.json",
        help="Write correlation table as JSON",
    )
    args = parser.parse_args()

    losses = load_losses(args.log_dir)
    peaks = find_peaks(losses, min_loss=args.min_loss, after_step=args.after_step)
    correlation = correlate_professor_spikes(losses, PROFESSOR_SPIKE_RUNS)

    print(f"Loaded {len(losses)} loss values (steps {losses[0][0]}–{losses[-1][0]})")
    print(f"\nTop post-baseline peaks (step > {args.after_step}, loss >= {args.min_loss}):")
    for step, loss in sorted(peaks, key=lambda x: -x[1])[:15]:
        print(f"  step {step:>5}: loss {loss:>8.2f}")

    print("\nProfessor spike steps:")
    loss_map = dict(losses)
    for target in (380, 648, 649, 850, 849):
        if target in loss_map:
            print(f"  step {target}: loss {loss_map[target]:.2f}")

    print("\nExploit correlation (marconi msfconsole run order → TensorBoard peaks):")
    print(f"{'~Step':>6}  {'Peak':>6}  {'Loss':>8}  Module")
    print("-" * 80)
    for row in correlation:
        print(
            f"{row['approx_step']:>6}  {row['step']:>6}  {row['loss']:>8.2f}  {row['module']}"
        )

    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "log_dir": args.log_dir,
        "total_steps": len(losses),
        "peaks": [{"step": s, "loss": round(v, 4)} for s, v in sorted(peaks, key=lambda x: -x[1])[:30]],
        "professor_steps": {
            str(k): round(loss_map[k], 4)
            for k in (380, 648, 649, 850, 849)
            if k in loss_map
        },
        "correlation": correlation,
        "exploit_runs": PROFESSOR_SPIKE_RUNS,
        "all_exploits_attempted": DEFAULT_EXPLOITS,
    }
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
