"""Track the frontier of candidate nets during hypergraph variable elimination.

The hypergraph produced by arisca has:
  - nets:  signals, each with a driver node (None for PIs) and loads
  - nodes: AND gates, each with two input nets and output nets

Elimination runs in reverse topological order: start from POs and work backward.
Track each net's output degree.  When a net's degree reaches zero all its
consumers have been processed and it enters the frontier.
"""

from __future__ import annotations

from typing import TypedDict


class TrainingSample(TypedDict):
    chosen_node: int
    poly_size_next: int
    frontier: list[int]
    poly_size: int
    step: int
    total_steps: int
    frontier_size: int


class FrontierTracker:
    """Replay elimination trace.  Emit one sample per step."""

    def __init__(self, meta: dict, node_to_idx: list[int]) -> None:
        nets = meta["hypergraph"]["nets"]
        nodes = meta["hypergraph"]["nodes"]

        self._map = node_to_idx
        self._seq: list[int] = meta["global_seq"]
        self._sizes: list[int] = meta["poly_sizes"]
        self._driver: list[int | None] = [n["driver"] for n in nets]
        self._num_nets = len(nets)

        # live output degree per net: how many gates still consume this net
        self._out_deg = [len(n["loads"]) for n in nets]

        # input net ids per node (strip negation)
        self._inputs: list[tuple[int, int]] = []
        for nd in nodes:
            (a, _), (b, _) = nd["inputs"]
            self._inputs.append((a, b))

    def replay(self) -> list[TrainingSample]:
        out_deg = list(self._out_deg)  # mutable copy

        # initial frontier: nets with zero output degree (POs), skip const
        frontier: set[int] = set()
        for ni in range(1, self._num_nets):
            if out_deg[ni] == 0:
                frontier.add(ni)

        total = len(self._seq)
        samples: list[TrainingSample] = []

        for step, net_id in enumerate(self._seq):
            chosen_node = self._map[net_id]

            samples.append({
                "chosen_node": chosen_node,
                "frontier": [self._map[n] for n in sorted(frontier)],
                "poly_size_next": self._sizes[step + 1],
                "poly_size": self._sizes[step],
                "step": step,
                "total_steps": total,
                "frontier_size": len(frontier),
            })

            # eliminate this net and process its driver gate
            frontier.discard(net_id)

            g = self._driver[net_id]
            if g is not None:
                for inp in self._inputs[g]:
                    out_deg[inp] -= 1
                    if out_deg[inp] == 0:
                        frontier.add(inp)

        return samples


def build_training_samples(meta: dict, node_to_idx: list[int]) -> list[TrainingSample]:
    return FrontierTracker(meta, node_to_idx).replay()
