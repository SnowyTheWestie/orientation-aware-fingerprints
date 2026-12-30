"""COAF/POAF fingerprints and conditional connectivity–orientation similarity.

A molecule contains one terminal [Hg] attachment marker. COAF6/POAF6 use
root-directed graphs; conditional S_C and S_O use unfolded, binary WL labels
from rounds 1–3 with the marker and its bond excluded. The marker establishes
edge directions only. No root-distance term is encoded in the WL labels.

The original folded fingerprint algorithms and the earlier signed component
functions are retained for backward compatibility. The 0–1 conditional S_O
is returned only by conditional_orientational_similarity().
"""

from __future__ import annotations

import hashlib
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Counter as CounterType, Dict, Hashable, Iterable, List, Mapping, Optional, Tuple

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors


class COAFError(ValueError):
    """Invalid attachment-rooted molecular graph."""


@dataclass(frozen=True)
class NodeData:
    atom_index: int
    element: str
    is_aromatic: bool
    formal_charge: int
    hybridization: Optional[str]
    morgan_invariant: int


@dataclass(frozen=True)
class EdgeData:
    source: int
    target: int
    bond_type: str
    is_aromatic: bool
    is_in_ring: bool


@dataclass(frozen=True)
class RootedGraph:
    root_id: int
    nodes: Dict[int, NodeData]
    edges: List[EdgeData]
    depths: Dict[int, int]


def _parse_smiles(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip():
        raise COAFError("SMILES must be a nonempty string")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise COAFError(f"Invalid SMILES: {smiles}")
    return mol


def _attachment_marker_index(mol, marker_symbol="Hg"):
    indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == marker_symbol]
    if len(indices) != 1:
        raise COAFError(f"Expected exactly one [{marker_symbol}] marker; found {len(indices)}")
    return indices[0]


def _depths_from_root(mol, root_id):
    depths = {root_id: 0}
    queue = deque([root_id])
    while queue:
        current = queue.popleft()
        for neighbor in sorted(a.GetIdx() for a in mol.GetAtomWithIdx(current).GetNeighbors()):
            if neighbor not in depths:
                depths[neighbor] = depths[current] + 1
                queue.append(neighbor)
    if len(depths) != mol.GetNumAtoms():
        raise COAFError("Molecule contains atoms unreachable from root")
    return depths


def build_rooted_graph(smiles: str, marker_symbol="Hg") -> RootedGraph:
    """Direct bonds away from the marker; duplicate equal-depth bonds both ways."""
    mol = _parse_smiles(smiles)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise COAFError("Expected one connected molecule")
    root_id = _attachment_marker_index(mol, marker_symbol)
    depths = _depths_from_root(mol, root_id)
    invariants = rdMolDescriptors.GetConnectivityInvariants(mol, includeRingMembership=True)
    nodes = {}
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        nodes[idx] = (NodeData(idx, "ROOT", False, 0, None, int(invariants[idx]))
                      if idx == root_id else
                      NodeData(idx, atom.GetSymbol(), atom.GetIsAromatic(),
                               atom.GetFormalCharge(), str(atom.GetHybridization()),
                               int(invariants[idx])))
    edges = []
    for bond in sorted(mol.GetBonds(), key=lambda b: (b.GetBeginAtomIdx(), b.GetEndAtomIdx())):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if depths[a] < depths[b]:
            directions = [(a, b)]
        elif depths[a] > depths[b]:
            directions = [(b, a)]
        else:
            directions = [(a, b), (b, a)]
        for start, end in directions:
            edges.append(EdgeData(start, end, str(bond.GetBondType()),
                                  bond.GetIsAromatic(), bond.IsInRing()))
    graph = RootedGraph(root_id, nodes, edges, depths)
    validate_rooted_graph(graph)
    return graph


def validate_rooted_graph(graph: RootedGraph) -> None:
    if graph.root_id not in graph.nodes or graph.depths.get(graph.root_id) != 0:
        raise COAFError("Invalid root")
    if graph.nodes[graph.root_id].element != "ROOT":
        raise COAFError("Root label must be ROOT")
    edge_keys = {(e.source, e.target, e.bond_type, e.is_aromatic, e.is_in_ring)
                 for e in graph.edges}
    if len(edge_keys) != len(graph.edges):
        raise COAFError("Duplicate directed edges")
    for e in graph.edges:
        if e.source not in graph.nodes or e.target not in graph.nodes:
            raise COAFError("Unknown endpoint")
        x, y = graph.depths[e.source], graph.depths[e.target]
        if x > y:
            raise COAFError("Backward edge")
        if x == y and (e.target, e.source, e.bond_type,
                       e.is_aromatic, e.is_in_ring) not in edge_keys:
            raise COAFError("Missing reciprocal lateral edge")


def initial_atom_labels(graph: RootedGraph):
    validate_rooted_graph(graph)
    return {i: "ROOT" if i == graph.root_id else node.morgan_invariant
            for i, node in graph.nodes.items()}


def _neighbor_contributions(graph, labels, node_id):
    incoming, outgoing, lateral = [], [], []
    for edge in graph.edges:
        if edge.source == node_id:
            direction = "outgoing" if graph.depths[edge.source] < graph.depths[edge.target] else "lateral"
            part = (direction, edge.bond_type, edge.is_in_ring, labels[edge.target])
            (outgoing if direction == "outgoing" else lateral).append(part)
        elif edge.target == node_id:
            direction = "incoming" if graph.depths[edge.source] < graph.depths[edge.target] else "lateral"
            part = (direction, edge.bond_type, edge.is_in_ring, labels[edge.source])
            (incoming if direction == "incoming" else lateral).append(part)
    return incoming, outgoing, lateral


def coaf_features(graph: RootedGraph, radius=3):
    """Multiset of original unfolded COAF labels, including radius zero."""
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    labels = initial_atom_labels(graph)
    features = Counter((0, label) for label in labels.values())
    for r in range(1, radius + 1):
        refined = {}
        for node in sorted(graph.nodes):
            incoming, outgoing, lateral = _neighbor_contributions(graph, labels, node)
            refined[node] = (labels[node], tuple(sorted(incoming)),
                             tuple(sorted(outgoing)), tuple(sorted(lateral)))
        labels = refined
        features.update((r, label) for label in labels.values())
    return features


def _sha256_integer(value: Any) -> int:
    return int.from_bytes(hashlib.sha256(repr(value).encode("utf-8")).digest(), "big")


def _fold_binary_features(features, n_bits):
    if n_bits <= 0:
        raise ValueError("n_bits must be positive")
    result = [0] * n_bits
    for feature in features:
        result[_sha256_integer(feature) % n_bits] = 1
    return result


def coaf_fingerprint(graph: RootedGraph, radius=3, n_bits=1024):
    return _fold_binary_features(coaf_features(graph, radius), n_bits)


def coaf_fingerprint_from_smiles(smiles, radius=3, n_bits=1024, marker_symbol="Hg"):
    return coaf_fingerprint(build_rooted_graph(smiles, marker_symbol), radius, n_bits)


def _graph_access(graph):
    outgoing = {i: [] for i in graph.nodes}
    incoming = {i: [] for i in graph.nodes}
    lookup = {}
    for edge in graph.edges:
        outgoing[edge.source].append(edge)
        incoming[edge.target].append(edge)
        lookup[(edge.source, edge.target)] = edge
    for i in graph.nodes:
        outgoing[i].sort(key=lambda e: (e.target, e.bond_type, e.is_aromatic, e.is_in_ring))
        incoming[i].sort(key=lambda e: (e.source, e.bond_type, e.is_aromatic, e.is_in_ring))
    return outgoing, incoming, lookup


def _stable_text_integer(fields):
    payload = "|".join(str(f) for f in fields).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def directed_linear_features(graph: RootedGraph, max_path_length=4):
    """Original POAF directed-path feature counts; length measured in edges."""
    if max_path_length < 1:
        raise ValueError("max_path_length must be >=1")
    validate_rooted_graph(graph)
    outgoing, _, lookup = _graph_access(graph)
    seeds = {i: _sha256_integer(s) for i, s in initial_atom_labels(graph).items()}
    features = Counter()

    def extend(path):
        if len(path) >= 2:
            backwards = path[::-1]
            current = seeds[backwards[0]]
            for downstream, upstream in zip(backwards[:-1], backwards[1:]):
                edge = lookup[(upstream, downstream)]
                bond_class = {"SINGLE":1, "DOUBLE":2, "TRIPLE":3, "AROMATIC":4}[edge.bond_type]
                current = _stable_text_integer((current, bond_class, seeds[upstream]))
                features[current] += 1
        if len(path) - 1 == max_path_length:
            return
        for edge in outgoing[path[-1]]:
            if edge.target not in path:
                extend(path + [edge.target])

    for start in sorted(graph.nodes):
        extend([start])
    return features


def directed_linear_fingerprint(graph: RootedGraph, max_path_length=4, n_bits=1024, binary=True):
    if n_bits <= 0:
        raise ValueError("n_bits must be positive")
    features = directed_linear_features(graph, max_path_length)
    fp = [0] * n_bits
    for feature, count in features.items():
        index = feature % n_bits
        fp[index] = 1 if binary else fp[index] + count
    return fp


def directed_linear_fingerprint_from_smiles(smiles, max_path_length=4,
                                             n_bits=1024, marker_symbol="Hg", binary=True):
    return directed_linear_fingerprint(build_rooted_graph(smiles, marker_symbol),
                                       max_path_length, n_bits, binary)


def _replace_marker_atom(mol, marker_symbol, replacement_symbol):
    number = Chem.GetPeriodicTable().GetAtomicNumber(replacement_symbol)
    if number <= 0:
        raise ValueError(f"Unknown replacement: {replacement_symbol}")
    edit = Chem.RWMol(mol)
    atom = edit.GetAtomWithIdx(_attachment_marker_index(mol, marker_symbol))
    atom.SetAtomicNum(number)
    atom.SetFormalCharge(0)
    result = edit.GetMol()
    Chem.SanitizeMol(result)
    return result


def ecfp_fingerprint(smiles, radius=3, n_bits=1024, *, marker_replacement=None,
                     marker_symbol="Hg"):
    """Standard RDKit ECFP; replacement='O' gives the carboxylic acid control."""
    if radius < 0 or n_bits <= 0:
        raise ValueError("Invalid radius or fingerprint length")
    mol = _parse_smiles(smiles)
    if marker_replacement is not None:
        mol = _replace_marker_atom(mol, marker_symbol, marker_replacement)
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits).GetFingerprint(mol)


def fingerprint_to_bitvect(fingerprint):
    if isinstance(fingerprint, DataStructs.ExplicitBitVect):
        return fingerprint
    values = list(fingerprint)
    if any(x not in (0, 1, False, True) for x in values):
        raise ValueError("Expected a binary fingerprint")
    result = DataStructs.ExplicitBitVect(len(values))
    for i, value in enumerate(values):
        if value:
            result.SetBit(i)
    return result


def fingerprint_to_bitstring(fingerprint):
    return fingerprint_to_bitvect(fingerprint).ToBitString()


def tanimoto_similarity(first, second):
    a, b = fingerprint_to_bitvect(first), fingerprint_to_bitvect(second)
    if a.GetNumBits() != b.GetNumBits():
        raise ValueError("Mismatched fingerprint lengths")
    return float(DataStructs.TanimotoSimilarity(a, b))


def connectivity_smiles(smiles, marker_symbol="Hg"):
    """Canonical H-capped SMILES with terminal [Hg] replaced by H."""
    mol = _parse_smiles(smiles)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise COAFError("Expected one connected molecule")
    marker_idx = _attachment_marker_index(mol, marker_symbol)
    marker = mol.GetAtomWithIdx(marker_idx)
    if marker.GetDegree() != 1 or marker.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE:
        raise COAFError("Root marker must have exactly one single bond")
    edit = Chem.RWMol(mol)
    edit.ReplaceAtom(marker_idx, Chem.Atom(1))
    parent = edit.GetMol()
    Chem.SanitizeMol(parent)
    parent = Chem.RemoveHs(parent)
    Chem.SanitizeMol(parent)
    return Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)


def ecfp_connectivity_fingerprint(smiles, radius=3, n_bits=1024, marker_symbol="Hg"):
    return ecfp_fingerprint(connectivity_smiles(smiles, marker_symbol), radius, n_bits)


def coaf_connectivity_features(smiles, radius=3, marker_symbol="Hg"):
    """Undirected WL feature multiset of the H-capped parent, rounds 0..radius."""
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    mol = _parse_smiles(connectivity_smiles(smiles, marker_symbol))
    invariant = rdMolDescriptors.GetConnectivityInvariants(mol, includeRingMembership=True)
    labels = {atom.GetIdx(): int(invariant[atom.GetIdx()]) for atom in mol.GetAtoms()}
    features = Counter((0, label) for label in labels.values())
    neighbors = {i: [] for i in labels}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge = (str(bond.GetBondType()), bond.IsInRing())
        neighbors[i].append((j, edge))
        neighbors[j].append((i, edge))
    for r in range(1, radius + 1):
        labels = {i: (labels[i], tuple(sorted(
            (bond_type, in_ring, labels[j])
            for j, (bond_type, in_ring) in neighbors[i]))) for i in sorted(labels)}
        features.update((r, label) for label in labels.values())
    return features


def coaf_connectivity_fingerprint(smiles, radius=3, n_bits=1024, marker_symbol="Hg"):
    return _fold_binary_features(coaf_connectivity_features(smiles, radius, marker_symbol), n_bits)


# Historical signed component functions, retained for backward compatibility.
# These are NOT the conditional 0..1 orientational similarity defined below.
def connectivity_similarity(smiles_a, smiles_b, descriptor="COAF", radius=3,
                            n_bits=1024, marker_symbol="Hg"):
    family = descriptor.upper().replace("_", "-")
    if family in ("ECFP", "ECFP-RN"):
        fn = ecfp_connectivity_fingerprint
    elif family == "COAF":
        fn = coaf_connectivity_fingerprint
    else:
        raise ValueError("descriptor must be 'ECFP' or 'COAF'")
    return tanimoto_similarity(fn(smiles_a, radius, n_bits, marker_symbol),
                               fn(smiles_b, radius, n_bits, marker_symbol))


def similarity_components(smiles_a, smiles_b, descriptor="COAF", radius=3,
                          n_bits=1024, marker_symbol="Hg"):
    """Historical signed S_O = S_R - S_C (NOT conditional S_O)."""
    family = descriptor.upper().replace("_", "-")
    sc = connectivity_similarity(smiles_a, smiles_b, descriptor, radius, n_bits, marker_symbol)
    if family in ("ECFP", "ECFP-RN"):
        fn = lambda s: ecfp_fingerprint(s, radius, n_bits, marker_symbol=marker_symbol)
    elif family == "COAF":
        fn = lambda s: coaf_fingerprint_from_smiles(s, radius, n_bits, marker_symbol)
    else:
        raise ValueError("descriptor must be 'ECFP' or 'COAF'")
    sr = tanimoto_similarity(fn(smiles_a), fn(smiles_b))
    return {"S_C": sc, "S_R": sr, "S_O": sr - sc}


def orientational_similarity(smiles_a, smiles_b, descriptor="COAF", radius=3,
                              n_bits=1024, marker_symbol="Hg"):
    """Historical signed contribution; use conditional_orientational_similarity for 0..1."""
    return similarity_components(smiles_a, smiles_b, descriptor, radius, n_bits, marker_symbol)["S_O"]


def similarity_components_both(smiles_a, smiles_b, radius=3, n_bits=1024, marker_symbol="Hg"):
    return {d: similarity_components(smiles_a, smiles_b, d, radius, n_bits, marker_symbol)
            for d in ("ECFP", "COAF")}


# Conditional, unfolded connectivity and orientation similarity (0..1)
from typing import FrozenSet

FeatureId = Tuple[int, Hashable]
PairedFeature = Tuple[FeatureId, FeatureId]


@dataclass(frozen=True)
class OrientationFeatures:
    """Binary COAF connectivity/direction feature pairs from one molecule."""

    paired: FrozenSet[PairedFeature]
    connectivity: FrozenSet[FeatureId]
    occurrences: int  # total atom x radius occurrences, before binary dedup


def _parent_with_orig_indices(smiles: str, marker_symbol: str):
    """Prepare H-capped parent while retaining the ORIGINAL atom-index mapping.

    RDKit retains custom atom properties through H removal. Atom indices are
    tracked via custom properties rather than atom-map numbers, to avoid
    changing molecular invariants or potentially interfering with canonicalization.
    """
    original = Chem.MolFromSmiles(smiles)
    if original is None:
        raise ValueError(f"Invalid rooted SMILES: {smiles!r}")
    markers = [a for a in original.GetAtoms() if a.GetSymbol() == marker_symbol]
    if len(markers) != 1:
        raise ValueError("Expected exactly one root marker")
    root = markers[0]
    if (root.GetDegree() != 1 or
            root.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE):
        raise ValueError("Root must have exactly one single bond")
    root_id = root.GetIdx()

    for atom in original.GetAtoms():
        if atom.GetIdx() != root_id:
            atom.SetIntProp("_coaf_original_atom_index", atom.GetIdx())

    edit = Chem.RWMol(original)
    edit.ReplaceAtom(root_id, Chem.Atom(1))  # Hg to explicit H
    parent = edit.GetMol()
    Chem.SanitizeMol(parent)
    parent = Chem.RemoveHs(parent)
    Chem.SanitizeMol(parent)

    orig_to_parent = {}
    for atom in parent.GetAtoms():
        if not atom.HasProp("_coaf_original_atom_index"):
            raise ValueError("Lost original atom indices during H capping")
        old_id = atom.GetIntProp("_coaf_original_atom_index")
        orig_to_parent[old_id] = atom.GetIdx()
        atom.ClearProp("_coaf_original_atom_index")

    # Use the original project's existing unrooting function as an invariant
    # check: an atom mapping problem must never be silently accepted.
    actual = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)
    expected = connectivity_smiles(smiles, marker_symbol=marker_symbol)
    if actual != expected:
        raise ValueError(f"H-capped parent does not match coaf.py: {actual} != {expected}")

    return parent, orig_to_parent


def coaf_paired_orientation_features(
    smiles: str, radius: int = 3, marker_symbol: str = "Hg"
) -> OrientationFeatures:
    """Return connected and directional COAF WL labels for the *same* centers.

    We reuse coaf.build_rooted_graph for original COAF depth/edge direction,
    and coaf.connectivity_smiles for H-capped chemistry verification.
    The two WL recurrences reproduce the neighbor encodings of coaf.py:
    - connectivity: (bond_type, ring_flag, neighbor_C)
    - direction: (incoming/outgoing/lateral, bond_type, ring_flag, neighbor_O)
      in the three original sorted incoming, outgoing, lateral collections.

    The root marker AND ITS BOND do not appear as features or WL messages.
    Unlike coaf.py's existing coaf_features, Morgan atom invariants here come
    from the unrooted parent in BOTH recurrences, so C and O differ only in
    the root-relative orientations of bonds. Radius 0 is excluded.
    """
    if not isinstance(radius, int) or radius < 1:
        raise ValueError("radius must be a positive integer")
    graph = build_rooted_graph(smiles, marker_symbol=marker_symbol)
    parent, orig_to_parent = _parent_with_orig_indices(smiles, marker_symbol)
    if len(orig_to_parent) != parent.GetNumAtoms():
        raise ValueError("Explicit non-root hydrogen atoms are not supported")
    ids = sorted(orig_to_parent)
    invariant_list = rdMolDescriptors.GetConnectivityInvariants(
        parent, includeRingMembership=True
    )
    seeds = {old: int(invariant_list[new]) for old, new in orig_to_parent.items()}

    # Original atom indices from the rooted graph, but NO Hg marker/bond.
    plain_adj = {old: [] for old in ids}
    to_original = {new: old for old, new in orig_to_parent.items()}
    for bond in parent.GetBonds():
        first = to_original[bond.GetBeginAtomIdx()]
        second = to_original[bond.GetEndAtomIdx()]
        attrs = (str(bond.GetBondType()), bool(bond.IsInRing()))
        plain_adj[first].append((second, *attrs))
        plain_adj[second].append((first, *attrs))

    # Original COAF directional edge list, including its treatment of
    # equal-depth bonds as TWO directed edges (and hence duplicate lateral
    # contributions in the original _neighbor_contributions helper).
    directed_adj = {old: {"incoming": [], "outgoing": [], "lateral": []} for old in ids}
    for edge in graph.edges:
        u, v = edge.source, edge.target
        if u == graph.root_id or v == graph.root_id:
            continue
        if u not in directed_adj or v not in directed_adj:
            raise ValueError("Rooted and unrooted atom index mapping disagree")
        attrs = (edge.bond_type, bool(edge.is_in_ring))
        if graph.depths[u] < graph.depths[v]:
            directed_adj[u]["outgoing"].append((v, *attrs))
            directed_adj[v]["incoming"].append((u, *attrs))
        elif graph.depths[u] == graph.depths[v]:
            directed_adj[u]["lateral"].append((v, *attrs))
            directed_adj[v]["lateral"].append((u, *attrs))
        else:
            raise ValueError("Original directed graph contains a backward edge")

    c_labels = seeds.copy()
    o_labels = seeds.copy()
    all_pairs = set()
    for iteration in range(1, radius + 1):
        new_c, new_o = {}, {}
        for center in ids:
            c_neighbors = tuple(sorted(
                (bond_type, in_ring, c_labels[neighbor])
                for neighbor, bond_type, in_ring in plain_adj[center]
            ))
            new_c[center] = (c_labels[center], c_neighbors)

            orientations = []
            for direction in ("incoming", "outgoing", "lateral"):
                orientations.append(tuple(sorted(
                    (direction, bond_type, in_ring, o_labels[neighbor])
                    for neighbor, bond_type, in_ring in directed_adj[center][direction]
                )))
            new_o[center] = (o_labels[center], *orientations)
        c_labels, o_labels = new_c, new_o
        all_pairs.update(
            ((iteration, c_labels[center]), (iteration, o_labels[center]))
            for center in ids
        )
    frozen_pairs = frozenset(all_pairs)
    return OrientationFeatures(
        paired=frozen_pairs,
        connectivity=frozenset(c for c, _ in frozen_pairs),
        occurrences=len(ids) * radius,
    )


def conditional_orientational_similarity(
    a: OrientationFeatures, b: OrientationFeatures
) -> dict:
    """Binary Tanimoto of paired WL features conditional on shared connectivity.

    If no radius>=1 connectivity environment is shared, S_orient is NaN, not 0.
    Returns support counts and ordinary unfolded connectivity Tanimoto as well.
    """
    shared_c = a.connectivity & b.connectivity
    union_c = a.connectivity | b.connectivity
    match_a = frozenset((c, o) for c, o in a.paired if c in shared_c)
    match_b = frozenset((c, o) for c, o in b.paired if c in shared_c)
    numerator = len(match_a & match_b)
    denominator = len(match_a | match_b)
    assert bool(shared_c) == bool(denominator)
    return {
        "S_C": len(shared_c) / len(union_c) if union_c else float("nan"),
        "S_orient": numerator / denominator if denominator else float("nan"),
        "n_shared_C": len(shared_c),
        "n_union_C": len(union_c),
        "n_orient_match": numerator,
        "n_orient_union": denominator,
        "n_orient_A": len(match_a),
        "n_orient_B": len(match_b),
    }


def coaf_conditional_orientational_similarity(
    smiles_a: str, smiles_b: str, radius: int = 3, marker_symbol: str = "Hg"
) -> dict:
    """Convenience method for two Hg-rooted SMILES.

    For thousands of pairs, cache coaf_paired_orientation_features once per
    molecule and call conditional_orientational_similarity on the cached objects.
    """
    return conditional_orientational_similarity(
        coaf_paired_orientation_features(smiles_a, radius, marker_symbol),
        coaf_paired_orientation_features(smiles_b, radius, marker_symbol),
    )


__all__ = [
    "COAFError", "NodeData", "EdgeData", "RootedGraph", "build_rooted_graph",
    "validate_rooted_graph", "initial_atom_labels", "coaf_features",
    "coaf_fingerprint", "coaf_fingerprint_from_smiles",
    "directed_linear_features", "directed_linear_fingerprint",
    "directed_linear_fingerprint_from_smiles", "ecfp_fingerprint",
    "fingerprint_to_bitvect", "fingerprint_to_bitstring", "tanimoto_similarity",
    "connectivity_smiles", "ecfp_connectivity_fingerprint",
    "coaf_connectivity_features", "coaf_connectivity_fingerprint",
    "connectivity_similarity", "similarity_components", "orientational_similarity",
    "similarity_components_both", "OrientationFeatures",
    "coaf_paired_orientation_features", "conditional_orientational_similarity",
    "coaf_conditional_orientational_similarity",
]
