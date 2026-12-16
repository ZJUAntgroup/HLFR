"""Compare both launch recipes without scheduling GPUs or reading any data."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile

here = Path(__file__).resolve().parent
repo = Path(os.getenv("MEGATRON_DIR", here.parents[1] / "Megatron-LM"))



def command(recipe, policy, directory):
    env = dict(os.environ, DRY_RUN="1", NODE_RANK="0", MASTER_ADDR="localhost",
               SAVE_DIR=directory, TOKENIZER_DIR=directory, DATA_PREFIX=directory + "/test")
    args = shlex.split(subprocess.check_output(
        ["bash", here / "train.sh", policy, recipe], env=env, text=True
    ))
    start = next(i for i, arg in enumerate(args) if arg.endswith("/pretrain_gpt.py"))
    for arg in args[start+1:]:
        if arg.startswith("--"):
            assert f"'{arg}'" in options or f'"{arg}"' in options, arg
    assert args[args.index("--moe-router-bias-update-rate")+1] == "0.001"
    return args


if __name__ == "__main__":
    options = (repo / "megatron/training/arguments.py").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        for ext in [".bin", ".idx"]:
            Path(tmp + "/test" + ext).touch()
        for recipe in ["smoke", "qwen16"]:
            a, b = [command(recipe, arm, tmp) for arm in ("e10", "hlfr")]
            assert len(a) == len(b)
            diff = {a[i-1]: (x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y}
            assert set(diff) == {"--save", "--moe-router-gpu-bias-update-rate"}, diff
            assert diff["--moe-router-gpu-bias-update-rate"] == ("0", "0.001")
            print(f"PASS {recipe}: only device rate and checkpoint path differ")
