from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Observation:
    frontier: list[int]       # padded to max_frontier, 0 = padding
    frontier_size: int = 0    # actual number of valid nodes


@dataclass
class _State:
    """Internal full state from arisca, before padding."""
    step: int
    poly: int
    frontier: list[int]       # raw, unpadded


class SCAEnv:
    STEP_REWARD = 1
    TERMINAL_SUCCESS_REWARD = 10.0
    TERMINAL_FAILURE_REWARD = -10.0

    def __init__(
        self,
        aig_path: str | os.PathLike[str],
        *,
        arisca: str | os.PathLike[str] = "arisca",
        max_frontier: int = 64,
        tmp_root: str | os.PathLike[str] | None = None,
        keep_tmp: bool = False,
        timeout: float = 30.0,
        extra_args: list[str] | None = None,
    ) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._stdout = None
        self._stderr = None
        self.tmp_dir: Path | None = None
        self.closed = False

        self.aig_path = Path(aig_path)
        if not self.aig_path.exists():
            raise FileNotFoundError(self.aig_path)

        self.arisca = Path(arisca)
        self.max_frontier = max_frontier
        self.keep_tmp = keep_tmp
        self.timeout = timeout
        self.extra_args = list(extra_args or [])

        self.tmp_dir = Path(tempfile.mkdtemp(prefix="deepsca_", dir=tmp_root))
        self.meta_path = self.tmp_dir / "meta.json"
        self.stdout_path = self.tmp_dir / "stdout.log"
        self.stderr_path = self.tmp_dir / "stderr.log"

        self.circuit_meta: dict[str, Any] = {}
        self.obs: Observation | None = None

        self._states: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stdout = self.stdout_path.open("w", encoding="utf-8")
        self._stderr = self.stderr_path.open("w", encoding="utf-8")

        self._proc = self._start()
        self._reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader.start()

        self._state = self._wait_state()
        self.circuit_meta = self._read_meta()
        self.obs = self._make_observation()

    @property
    def observation(self) -> Observation:
        if self.obs is None:
            raise RuntimeError("arisca has not emitted a state")
        return self.obs

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self.closed:
            raise RuntimeError("env is closed")
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("arisca is not running")

        if action < 0 or action >= self.observation.frontier_size:
            raise IndexError(action)

        prev_obs = self.observation
        prev_state = self._state

        info: dict[str, Any] = {
            "chosen_node": prev_obs.frontier[action],
            "poly_size": prev_state.poly,
        }

        try:
            self._proc.stdin.write(f"{action}\n")
            self._proc.stdin.flush()
        except OSError:
            done = True
            reward = self.STEP_REWARD + self.TERMINAL_FAILURE_REWARD
            info.update(self._terminal_info("broken_pipe"))
            return self.obs, reward, done, False, info

        try:
            self._state = self._wait_state()
            done = False
        except TimeoutError:
            done = True
            reward = self.STEP_REWARD + self.TERMINAL_FAILURE_REWARD
            self._stop_process()
            info.update(self._terminal_info("timeout"))
            return self.obs, reward, done, False, info
        except StopIteration:
            done = True

        if done:
            info.update(self._terminal_info("process_exit"))
            reward = self.STEP_REWARD + (
                self.TERMINAL_SUCCESS_REWARD
                if info["returncode"] == 0
                else self.TERMINAL_FAILURE_REWARD
            )
        else:
            reward = self.STEP_REWARD
            poly_old = prev_state.poly
            poly_new = self._state.poly
            if poly_old > 0 and poly_new > poly_old:
                reward -= (poly_new - poly_old) / poly_old

        self.obs = self._make_observation()
        info["poly_size"] = self._state.poly
        return self.obs, reward, done, False, info

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True

        if self._proc is not None and self._proc.poll() is None:
            self._stop_process()

        if self._stdout is not None:
            self._stdout.close()
        if self._stderr is not None:
            self._stderr.close()
        if self.tmp_dir is not None and not self.keep_tmp:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def __enter__(self) -> SCAEnv:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "closed"):
            self.close()

    def _make_observation(self) -> Observation:
        frontier, fsize = self._pad_frontier(self._state.frontier)
        return Observation(frontier=frontier, frontier_size=fsize)

    def _terminal_info(self, reason: str) -> dict[str, Any]:
        return {
            "termination_reason": reason,
            "returncode": self._proc.poll() if self._proc is not None else None,
            "stderr_path": str(self.stderr_path),
            "stdout_path": str(self.stdout_path),
        }

    def _stop_process(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        self._proc.terminate()
        try:
            self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=2)

    def _start(self) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [
                str(self.arisca),
                str(self.aig_path),
                "-m", "interactive",
                "-e", "skip",
                "--meta-file", str(self.meta_path),
                *self.extra_args,
            ],
            stdin=subprocess.PIPE,
            stdout=self._stdout,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        line = ""
        while True:
            char = self._proc.stderr.read(1)
            if char == "":
                break
            self._stderr.write(char)
            self._stderr.flush()
            line += char
            if char == "\n":
                self._parse_line(line.strip())
                line = ""
        if line:
            self._parse_line(line.strip())

    def _parse_line(self, line: str) -> None:
        label, sep, text = line.partition(">")
        if sep == "" or label.strip() != "state":
            return
        try:
            state = json.loads(text)
        except json.JSONDecodeError:
            return
        if state.get("event") == "interactive_state":
            self._states.put(state)

    def _wait_state(self) -> _State:
        end = time.monotonic() + self.timeout
        while self._proc is not None and self._proc.poll() is None:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"timeout waiting for arisca state: {self.stderr_path}")
            try:
                raw = self._states.get(timeout=min(0.1, left))
            except queue.Empty:
                continue
            return _State(
                step=int(raw["step"]),
                poly=int(raw["poly_size"]),
                frontier=[int(x) for x in raw["frontier"]],
            )
        raise StopIteration

    def _pad_frontier(self, frontier: list[int]) -> tuple[list[int], int]:
        n = len(frontier)
        if n > self.max_frontier:
            warnings.warn(
                f"frontier size {n} exceeds max_frontier {self.max_frontier}, truncating"
            )
            frontier = frontier[:self.max_frontier]
            n = self.max_frontier
        padded = frontier + [0] * (self.max_frontier - n)
        return padded, n

    def _read_meta(self) -> dict[str, Any]:
        if not self.meta_path.exists():
            return dict(self.circuit_meta)
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return dict(self.circuit_meta)
