"""Does a finished run follow a recipe? Compares a run's config.json with the command line a job would give
course/tools/train_centernet.py, so that a run trained elsewhere (A1 reuses E2's RGB runs as its paired arms,
docs/prereg/A1-L2-hareket-kanali.md §4) is accepted only when it is the run the job would have made.

    python -m course.tools.recipe_check <run dir>/config.json -- <train_centernet arguments>

Exit 0 when they agree, 1 with one line per difference. Compared: every key of config["args"] (both sides parsed
by train_centernet's own parser, so defaults count too; a key one side lacks is a difference) except the ones
that name the run rather than its recipe (RUN_KEYS); a flag of ADDED_KEYS that the run's config lacks (the run
predates it) counts as that flag's old value, so E2's runs stay the baseline of --giou 0; --data as a resolved
path; --init by file name (the directory is the run's own, the checkpoint kind is not: ema_0.999.npz vs last.npz
is a difference); the model config {c, head_c, levels, skip, seed} and its input channels; the motion section of
config.json is there iff the recipe has --motion; --width-weights as a resolved path, a run without the key
(before the flag) counting as none."""
import json
import sys
from pathlib import Path

from course.centernet.motion import N_EXTRA

# flags added after runs that a recipe still compares against were made: a run whose config lacks one was made by
# code without it, which is the flag at this value (A3: --giou 0 is the loss before it, bit for bit)
ADDED_KEYS = {"giou": 0.0, "pseudo": "", "pseudo_ratio": 0.5, "pseudo_weight": 0.5}   # S1: no --pseudo = E2's runs
RUN_KEYS = ("out", "prereg", "progress", "motion", "motion_drop", "init", "width_weights")
MODEL_KEYS = ("c", "head_c", "levels", "skip", "seed")
_MISSING = "<missing>"


def recipe_args(argv):
    from course.tools.train_centernet import build_parser
    return vars(build_parser().parse_args(argv))


def differences(config, argv):
    """[str]: how the run of `config` (a loaded config.json) differs from train_centernet `argv`."""
    want, got = recipe_args(argv), config.get("args", {})
    out = []
    for k in sorted(set(want) | set(got)):
        if k in RUN_KEYS:
            continue
        a, b = got.get(k, _MISSING), want.get(k, _MISSING)
        if a is _MISSING and k in ADDED_KEYS:
            a = ADDED_KEYS[k]
        if k == "data" and isinstance(a, str) and isinstance(b, str):
            a, b = str(Path(a).resolve()), str(Path(b).resolve())
        if a != b:
            out.append(f"args.{k}: run {a!r}, recipe {b!r}")
    ia, ib = got.get("init") or "", want.get("init") or ""
    if Path(ia).name != Path(ib).name:
        out.append(f"args.init: run {ia!r}, recipe {ib!r} (checkpoint file differs)")
    model = config.get("model", {})
    for k in MODEL_KEYS:
        if model.get(k, _MISSING) != want[k]:
            out.append(f"model.{k}: run {model.get(k, _MISSING)!r}, recipe {want[k]!r}")
    in_ch = 3 + (N_EXTRA if want["motion"] else 0)
    if model.get("in_ch", 3) != in_ch:
        out.append(f"model.in_ch: run {model.get('in_ch', 3)}, recipe {in_ch}")
    if ("motion" in config) != bool(want["motion"]):
        out.append(f"motion: run {'with' if 'motion' in config else 'without'} a motion channel, recipe "
                   f"{'with' if want['motion'] else 'without'}")
    wa, wb = got.get("width_weights") or "", want.get("width_weights") or ""   # a run before the flag lacks the key
    if bool(wa) != bool(wb) or (wa and str(Path(wa).resolve()) != str(Path(wb).resolve())):
        out.append(f"args.width_weights: run {wa!r}, recipe {wb!r}")
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(__doc__)
    cfg, rest = Path(argv[0]), argv[1:]
    if rest[:1] == ["--"]:
        rest = rest[1:]
    diffs = differences(json.loads(cfg.read_text()), rest)
    for d in diffs:
        print(f"{cfg}: {d}")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
