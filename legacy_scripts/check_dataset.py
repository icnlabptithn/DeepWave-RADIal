import argparse
import numpy as np
import matplotlib.pyplot as plt

from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    ds = RADIalReady(args.data_root, difficult=False)
    n = min(args.n, len(ds))
    print("Dataset length:", len(ds))

    for i in range(n):
        item = ds[i]
        radar = item["radar_fft"]
        free = item["free"]
        print(f"[{i}] sample_id={item['sample_id']} radar_fft={radar.shape} dtype={radar.dtype} free={free.shape} free_ratio={free.mean():.3f}")

        plt.figure()
        plt.title(f"sample {item['sample_id']} free-space mask (polar)")
        plt.imshow(free.astype(np.uint8), aspect="auto")
        plt.xlabel("azimuth bins")
        plt.ylabel("range bins")
        out = f"debug_sample_{item['sample_id']}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved:", out)


if __name__ == "__main__":
    main()
