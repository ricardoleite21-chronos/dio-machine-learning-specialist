"""Reproduce individual modules or a whole curriculum."""

import argparse
from .common import ROOT, outdir
from .classical import module1, module2, module3, module4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--module", choices=["all", "1", "2", "3", "4", "5", "6", "7", "8"], default="all"
    )
    parser.add_argument("--output", default=str(ROOT / "outputs"))
    parser.add_argument(
        "--quick", action="store_true", help="Tiny neural/YOLO run for smoke tests, not benchmark"
    )
    parser.add_argument(
        "--skip-yolo",
        action="store_true",
        help="Skip the optional YOLO training (explicitly recorded)",
    )
    a = parser.parse_args()
    d = outdir(a.output)
    for n, f in [(1, module1), (2, module2), (3, module3), (4, module4)]:
        if a.module in ("all", str(n)):
            print(f"Module {n}: {f(d)}", flush=True)
    if a.module in ("all", "5"):
        from .deep import module5

        print(f"Module 5: {module5(d, quick=a.quick)}", flush=True)
    if a.module in ("all", "6"):
        from .deep import module6

        print(f"Module 6: {module6(d, quick=a.quick)}", flush=True)
    if a.module in ("all", "7"):
        from .vision import module7

        print(f"Module 7: {module7(d)}", flush=True)
    if a.module in ("all", "8"):
        from .vision import module8

        print(f"Module 8: {module8(d, quick=a.quick, skip_yolo=a.skip_yolo)}", flush=True)


if __name__ == "__main__":
    main()
