"""Convert circuit formats (AIGER, circuit_meta JSON) into pretrain graph dicts."""

from __future__ import annotations

import warnings
import torch


def meta_to_graph(meta: dict) -> dict:
    """Convert arisca circuit_meta (hypergraph) → pretrain graph dict."""
    nets = meta['hypergraph']['nets']
    nodes = meta['hypergraph']['nodes']

    net_driver = {ni: net['driver'] for ni, net in enumerate(nets)}
    const_net_id = 0

    pi_net_to_idx = {}
    for ni, driver in net_driver.items():
        if ni != const_net_id and driver is None:
            pi_net_to_idx[ni] = len(pi_net_to_idx)

    node_feat, parent_left, parent_right = [], [], []
    and_to_idx = {}

    for _ in pi_net_to_idx:
        node_feat.append([0., 0., 0.])
        parent_left.append(-1)
        parent_right.append(-1)

    for ni, node in enumerate(nodes):
        and_to_idx[ni] = len(node_feat)
        in0, in1 = node['inputs']
        left_net, neg_left = in0
        right_net, neg_right = in1
        node_feat.append([1., float(neg_left), float(neg_right)])

        def driver_to_parent(net_id: int) -> int:
            if net_id == const_net_id:
                warnings.warn(
                    f'skip circuit with const net input: node={ni}, net={net_id}',
                    stacklevel=2,
                )
                raise ValueError(f'const net input is not supported: node={ni}, net={net_id}')
            d = net_driver[net_id]
            if d is None:
                return pi_net_to_idx[net_id]
            return and_to_idx[d]

        parent_left.append(driver_to_parent(left_net))
        parent_right.append(driver_to_parent(right_net))

    max_net_id = max(
        [const_net_id, *pi_net_to_idx.keys()]
        + [out for node in nodes for out in node.get('outputs', [])]
    )
    net_to_idx = [-1] * (max_net_id + 1)
    for net_id, idx in pi_net_to_idx.items():
        net_to_idx[net_id] = idx
    for ni, node in enumerate(nodes):
        for net_id in node.get('outputs', []):
            net_to_idx[net_id] = and_to_idx[ni]

    graph = _build(node_feat, parent_left, parent_right)
    graph['node_to_idx'] = torch.tensor(net_to_idx, dtype=torch.long)
    return graph


def aig_to_graph(path: str) -> dict:
    """Parse an AIGER file (.aig binary or .aag ASCII) → pretrain graph dict."""
    with open(path, 'rb') as f:
        data = f.read()

    # --- header ---
    nl = data.index(b'\n')
    header = data[:nl].decode('ascii').strip().split()
    assert header[0] in ('aag', 'aig'), f'not an AIGER file: {path}'
    _, I, L, O, A = map(int, header[1:6])
    assert L == 0, f'latches not supported: {path}'
    pos = nl + 1

    is_binary = header[0] == 'aig'

    if is_binary:
        return _read_binary(data, pos, I, O, A, L, path)
    else:
        return _read_ascii(data, pos, I, O, A, path)


# ---------------------------------------------------------------------------
# Binary AIGER
# ---------------------------------------------------------------------------

def _read_delta(data: bytes, pos: int) -> tuple[int, int]:
    """Read a delta-encoded unsigned integer, return (value, new_pos)."""
    val = shift = 0
    while True:
        b = data[pos]; pos += 1
        val |= (b & 0x7f) << (7 * shift)
        if (b & 0x80) == 0:
            return val, pos
        shift += 1


def _read_binary(data: bytes, pos: int, I: int, O: int, A: int, L: int, path: str) -> dict:
    node_feat, parent_left, parent_right = [], [], []
    # PIs are implicit in binary AIG: literals 2, 4, 6, ..., I*2
    for _ in range(I):
        node_feat.append([0., 0., 0.])
        parent_left.append(-1)
        parent_right.append(-1)

    # skip O ASCII PO lines
    for _ in range(O):
        pos = data.index(b'\n', pos) + 1

    # ANDs: delta-encoded. out_lit starts at (I+L)*2 + 2
    expected_lhs = (I + L) * 2 + 2

    def lit_info(lit: int):
        if lit in (0, 1):
            warnings.warn(
                f'skip AIG with const literal input: path={path}, literal={lit}',
                stacklevel=2,
            )
            raise ValueError(f'const literal input is not supported: {lit}')
        idx = lit // 2 - 1
        neg = lit & 1
        if idx < I:
            return idx, neg
        return I + (idx - I), neg

    for _ in range(A):
        d0, pos = _read_delta(data, pos)
        d1, pos = _read_delta(data, pos)

        out_lit = expected_lhs
        rhs0_lit = out_lit - d0
        rhs1_lit = rhs0_lit - d1
        expected_lhs += 2

        left, neg_l = lit_info(rhs0_lit)
        right, neg_r = lit_info(rhs1_lit)

        node_feat.append([1., float(neg_l), float(neg_r)])
        parent_left.append(left)
        parent_right.append(right)

    return _build(node_feat, parent_left, parent_right)


# ---------------------------------------------------------------------------
# ASCII AAG
# ---------------------------------------------------------------------------

def _read_ascii(data: bytes, pos: int, I: int, O: int, A: int, path: str) -> dict:
    node_feat, parent_left, parent_right = [], [], []
    for _ in range(I):
        node_feat.append([0., 0., 0.])
        parent_left.append(-1)
        parent_right.append(-1)

    lines = data[pos:].decode('ascii').split()
    it = iter(lines[I + O:])  # skip PI and PO literals

    def lit_info(lit: int):
        if lit in (0, 1):
            warnings.warn(
                f'skip AAG with const literal input: path={path}, literal={lit}',
                stacklevel=2,
            )
            raise ValueError(f'const literal input is not supported: {lit}')
        idx = lit // 2 - 1
        neg = lit & 1
        if idx < I:
            return idx, neg
        return I + (idx - I), neg

    for _ in range(A):
        try:
            _, in0, in1 = int(next(it)), int(next(it)), int(next(it))
        except StopIteration:
            break
        left, neg_l = lit_info(in0)
        right, neg_r = lit_info(in1)
        node_feat.append([1., float(neg_l), float(neg_r)])
        parent_left.append(left)
        parent_right.append(right)

    return _build(node_feat, parent_left, parent_right)


# ---------------------------------------------------------------------------
# internal
# ---------------------------------------------------------------------------

def _compute_reconv_labels(
    parent_left: list[int],
    parent_right: list[int],
    forward_level: torch.Tensor,
) -> torch.Tensor:
    """Identify reconvergence nodes. A node is reconvergent if >=2 paths from the
    same source (fanout>1) converge here. Picks the highest-level source."""
    N = len(parent_left)

    fanin_list: list[list[int]] = [[] for _ in range(N)]
    fanout_list: list[list[int]] = [[] for _ in range(N)]
    for c in range(N):
        for p in (parent_left[c], parent_right[c]):
            if p >= 0:
                fanin_list[c].append(p)
                fanout_list[p].append(c)

    max_level = int(forward_level.max().item())
    level_list: list[list[int]] = [[] for _ in range(max_level + 1)]
    for i in range(N):
        level_list[int(forward_level[i].item())].append(i)

    has_fanout_gt_1 = [len(fo) > 1 for fo in fanout_list]

    FOL: list[set[int]] = [set() for _ in range(N)]
    fanout_num = [len(fo) for fo in fanout_list]
    is_del = [False] * N
    is_rc = torch.zeros(N, dtype=torch.float)

    for level in range(max_level + 1):
        if level == 0:
            for idx in level_list[0]:
                if has_fanout_gt_1[idx]:
                    FOL[idx].add(idx)
        else:
            for idx in level_list[level]:
                pre = fanin_list[idx]
                assert len(pre) == 2, f'AND node {idx} has {len(pre)} fanins'

                p0, p1 = pre[0], pre[1]
                if is_del[p0] or is_del[p1]:
                    raise RuntimeError(f'FOL already deleted for node {idx}')

                s_small, s_big = FOL[p0], FOL[p1]
                if len(s_small) > len(s_big):
                    s_small, s_big = s_big, s_small

                best_level = -1
                for src in s_small:
                    if src in s_big:
                        lvl = int(forward_level[src].item())
                        if lvl > best_level:
                            best_level = lvl
                            is_rc[idx] = 1.0

                FOL[idx] = s_small | s_big
                if has_fanout_gt_1[idx]:
                    FOL[idx].add(idx)

                for p in pre:
                    fanout_num[p] -= 1
                    if fanout_num[p] == 0:
                        FOL[p].clear()
                        is_del[p] = True

    return is_rc


def _topo_levels(parent_left, parent_right, N):
    indeg, children = [0] * N, [[] for _ in range(N)]
    for c in range(N):
        for p in (parent_left[c], parent_right[c]):
            if p >= 0:
                children[p].append(c)
                indeg[c] += 1
    level = torch.zeros(N, dtype=torch.long)
    queue = [i for i in range(N) if indeg[i] == 0]
    for u in queue:
        for v in children[u]:
            level[v] = max(level[v], level[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return level


def _build(node_feat, parent_left, parent_right):
    N = len(node_feat)
    forward_level = _topo_levels(parent_left, parent_right, N)
    is_rc = _compute_reconv_labels(parent_left, parent_right, forward_level)
    return {
        'node_feat': torch.tensor(node_feat, dtype=torch.float),
        'parent_left': torch.tensor(parent_left, dtype=torch.long),
        'parent_right': torch.tensor(parent_right, dtype=torch.long),
        'forward_level': forward_level,
        'is_rc': is_rc,
        'N': N,
        'node_to_idx': torch.arange(N, dtype=torch.long),
    }
