"""Use the CPU WebShop simulator from its isolated Python environment."""

import json
import os
import selectors
import signal
import subprocess
from pathlib import Path


def source_root():
    work = Path(os.environ.get("ALF_WORK", Path(__file__).resolve().parents[6] / "work"))
    return Path(os.environ.get("WEBSHOP_ROOT", work / "webshop")).expanduser().resolve() / "source"


def split_cases(catalog, profile, split):
    cases = catalog["cases"]
    if profile == "full":
        if len(cases) <= 1500:
            raise ValueError("Full WebShop needs more than 1,500 human goals")
        return cases[1500:] if split == "train" else cases[500:1500]

    # Split the 1k-products smoke benchmark by product, including every goal
    # for a product in the same split. This is separate from the full split.
    products = sorted({case["asin"] for case in cases})
    dev_products = set(products[::5])
    is_dev = split == "dev"
    selected = [case for case in cases if (case["asin"] in dev_products) == is_dev]
    if not selected:
        raise ValueError(f"Empty small WebShop {split} split")
    return selected


class WebShopClient:
    def __init__(self, profile, slots):
        source = source_root()
        if not (source / "web_agent_site").is_dir():
            raise FileNotFoundError(f"WebShop source is missing at {source}. Run tools/setup_webshop.sh.")
        alternate_python = os.environ.get("WEBSHOP_PYTHON")
        if alternate_python:
            launcher = [str(Path(alternate_python).expanduser())]
        else:
            launcher = [
                os.environ.get("CONDA_EXE", "conda"), "run", "--no-capture-output",
                "-n", os.environ.get("WEBSHOP_CONDA_ENV", "webshop-cpu"), "python",
            ]
        timeout = float(os.environ.get("WEBSHOP_TIMEOUT_SECONDS", "600"))
        if timeout <= 0:
            raise ValueError("WEBSHOP_TIMEOUT_SECONDS must be positive")
        self.timeout = timeout
        self.process = subprocess.Popen(
            [*launcher, "-u", str(Path(__file__).with_name("simulator.py")), str(source), profile, str(slots)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "42"},
        )
        try:
            self.catalog = self.call("catalog")
        except BaseException:
            self.close()
            raise

    def call(self, operation, values=None):
        request = json.dumps({"operation": operation, "values": values})
        self.process.stdin.write(request + "\n")
        self.process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(self.timeout):
                raise TimeoutError(f"WebShop subprocess timed out during {operation}")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"WebShop subprocess exited during {operation}; check its stderr")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(f"WebShop {operation}: {result['error']}")
        return result["value"]

    def close(self):
        if self.process.poll() is not None:
            self.process.stdin.close()
            self.process.stdout.close()
            return
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        finally:
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
