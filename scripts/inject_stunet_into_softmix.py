#!/usr/bin/env python3
"""Inject Abl2-hardft STU weights into a softmix Full checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--softmix", required=True, help="softmix Full best.pt")
    ap.add_argument("--stunet", required=True, help="Abl2 / hardft STU best.pt")
    ap.add_argument("--out", required=True, help="output init checkpoint")
    args = ap.parse_args()

    soft = torch.load(args.softmix, map_location="cpu")
    if isinstance(soft, dict) and "state_dict" in soft:
        soft = soft["state_dict"]
    stu = torch.load(args.stunet, map_location="cpu")
    if isinstance(stu, dict) and "state_dict" in stu:
        stu = stu["state_dict"]

    n = 0
    for k, v in stu.items():
        sk = k if k.startswith("stunet.") else f"stunet.{k}"
        if sk in soft and tuple(soft[sk].shape) == tuple(v.shape):
            soft[sk] = v
            n += 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(soft, args.out)
    print(f"injected stunet keys={n} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
