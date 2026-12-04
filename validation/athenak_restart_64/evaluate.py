"""Evaluate a frozen stress adapter on archived states, optionally run one forecast."""

import argparse
import csv
import json
from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.restart_2d import restart

from .common import DATA, DECK, DX, X, errors, fields, index, snapshot, summary


def transfer(tau, W):
    _, u, v = np.moveaxis(W, -1, 0)
    xx, xy, yy = np.moveaxis(tau, -1, 0)

    def d(q, axis):
        return (np.roll(q, -1, axis) - np.roll(q, 1, axis)) / (2 * DX)

    return -(xx * d(u, 1) + xy * (d(u, 0) + d(v, 1)) + yy * d(v, 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", help="importable JAX adapter module (omit for zero stress)")
    p.add_argument("--weights", type=Path, help="frozen checkpoint passed to load_weights")
    p.add_argument(
        "--times",
        type=int,
        nargs="+",
        default=[21],
        choices=range(21, 46),
        help="nominal seed-1618 snapshot labels for direct stress scoring",
    )
    p.add_argument(
        "--forecast-to",
        type=int,
        choices=range(22, 46),
        help="optional end snapshot label, starting from the first --times label",
    )
    p.add_argument("--output", type=Path, required=True, help="new directory")
    args = p.parse_args()
    if not jax.config.x64_enabled:
        p.error("use JAX_ENABLE_X64=1 for the validated workflow")
    if args.weights and not args.model:
        p.error("--weights requires --model")
    if args.forecast_to and args.forecast_to <= args.times[0]:
        p.error("forecast end must follow the initial sample")
    fn = weights = None
    if args.model:
        adapter = import_module(args.model)
        fn = adapter.predict_stress
        weights = jax.device_put(adapter.load_weights(args.weights))
    score = jax.jit(fn) if fn else None
    rows = []
    names = ("tau_xx", "tau_xy", "tau_yy")
    source = index()
    for n in args.times:
        U, t = snapshot(n)
        W = np.concatenate([U[..., :1], U[..., 1:] / U[..., :1]], axis=-1)
        pred = np.asarray(score(weights, jnp.asarray(W))) if score else np.zeros_like(W)
        if pred.shape != W.shape or pred.dtype.kind != "f" or not np.isfinite(pred).all():
            raise ValueError("Expected finite floating [64,64,3] stress in code units")
        with np.load(DATA / source[n]["coarse_64_path"], allow_pickle=False) as z:
            truth = np.stack([z[k] for k in names], axis=-1)
            np.testing.assert_allclose(transfer(truth, W), z["pi"], atol=2e-15, rtol=1e-11)
            for key, q in zip((*names, "pi"), (*np.moveaxis(pred, -1, 0), transfer(pred, W))):
                rows.append(
                    dict(
                        nominal=n,
                        time=t,
                        field=key,
                        mean=q.mean(),
                        target_mean=z[key].mean(),
                        **errors(q, z[key]),
                    )
                )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "offline.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    info = dict(
        seed=1618,
        model=args.model,
        weights=str(args.weights) if args.weights else None,
        requested=args.times,
        device=jax.devices()[0].device_kind,
        deck=str(DECK),
    )
    if args.forecast_to:
        initial, t0 = snapshot(args.times[0])
        dns, end = snapshot(args.forecast_to)
        final = np.asarray(
            restart(
                *np.moveaxis(initial, -1, 0), t0, end, DECK, predict_stress=fn, sgs_weights=weights
            )
        )
        if (final[..., 0] <= 0).any():
            raise ValueError("non-positive final density")
        info.update(
            t0=t0,
            end=end,
            forecast=summary(final),
            filtered_dns=summary(dns),
            errors={k: errors(q, fields(dns)[k]) for k, q in fields(final).items()},
        )
        np.savez_compressed(
            args.output / "forecast.npz",
            initial=initial,
            conserved=final,
            time=end,
            t0=t0,
            x=X,
            y=X,
        )
    (args.output / "evaluation.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
