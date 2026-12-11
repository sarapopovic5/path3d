"""Make the decoder-only DPT checkpoint the package ships, and prove it works.

    python scripts/make_dpt_decoder.py dpt_v2.pt src/path3d/models/dpt_v2_decoder.pt

A full checkpoint holds the UNI2-h encoder as well as the decoder (~2.7 GB,
and UNI2-h's weights may not be redistributed). The encoder is frozen in
training, so only the decoder is needed: at load time the encoder is rebuilt
from the Hugging Face cache.

Three checks, any failure exits non-zero and leaves no output file:

1. every encoder weight in the full checkpoint equals UNI2-h's published
   weights (the encoder really was frozen);
2. the written file loads back, rebuilding the encoder, and its fingerprint
   matches;
3. the full model and the rebuilt one give identical logits on the same tiles.

Run it inside the image, where UNI2-h is in the Hugging Face cache (README,
step 3). Check 3 runs both models on the CPU and holds them in memory at
once: give the job ~16 GB of RAM and a few minutes.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# UNI2-h comes from the Hugging Face cache (README, step 3). Online, a gated
# repo answers 401 to a container that cannot see the login token, even when
# the weights are cached. Read before huggingface_hub is first imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("full_checkpoint", type=Path, help="full .pt from save_dpt_model")
    parser.add_argument("out", type=Path, help="decoder-only .pt to write")
    parser.add_argument("--tiles", type=int, default=2, help="tiles for the logits check")
    args = parser.parse_args(argv)

    import path3d.segmentation as sg

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    try:
        summary = sg.save_dpt_decoder(args.full_checkpoint, tmp)
        print(f"1. encoder matches UNI2-h; {summary['n_decoder_tensors']} decoder tensors, "
              f"{summary['num_classes']} classes, encoder {summary['encoder_sha256'][:12]}",
              flush=True)

        n = summary["num_classes"]
        rebuilt = sg.load_dpt_model(tmp, n)
        print("2. decoder loads back onto a rebuilt encoder", flush=True)

        # On the CPU, where the same weights and input give bit-identical
        # output; GPU kernels may not.
        full = sg.load_dpt_model(args.full_checkpoint, n)
        g = torch.Generator().manual_seed(0)
        x = torch.randn(args.tiles, 3, sg._SEG_IMG_SIZE, sg._SEG_IMG_SIZE, generator=g)
        with torch.inference_mode():
            a, b = full(x), rebuilt(x)
        if not torch.equal(a, b):
            diff = (a - b).abs().max().item()
            raise ValueError(f"logits differ between full and rebuilt models (max |diff| {diff:g})")
        print(f"3. identical logits on {args.tiles} tiles", flush=True)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    tmp.replace(args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
