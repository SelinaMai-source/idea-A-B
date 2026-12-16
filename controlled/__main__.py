from .protocol import *
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["audit", "train", "evaluate", "sanity", "prepare"])
    p.add_argument("--direction", choices=ORDER)
    p.add_argument("--method")
    p.add_argument("--seed", type=int, choices=SEEDS)
    args = p.parse_args()
    if args.stage == "audit":
        from .report import audit, verify

        return verify(args.direction) if args.direction else audit()
    if args.stage == "sanity":
        for k in ORDER:
            sanity(k, module(k))
            print("sanity", k, "ok")
        return
    if args.stage == "prepare":
        from embodied_shared.data import check_data, verify_model
        from .prepare import votes, long_ids
        from .alfred import prepare

        verify_model()
        check_data()
        if (
            not (CACHE / "alfred.json").exists()
            or not (CACHE / "alfred_traces.json").exists()
        ):
            prepare()
        long_ids()
        if not all(
            (CACHE / f"votes-{k}.npz").exists() for k in ["train", "dev", "test"]
        ):
            votes()
        return
    execute(args)


if __name__ == "__main__":
    main()
