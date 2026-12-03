# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Check whether all zero-, one- and two-column DEM errors can be distinguished."""
import argparse
from collections import defaultdict
from itertools import product
import json
from math import prod

import numpy as np
import stim

from ..statistics import mask


def ambiguity(dem):
    """Return two explanations of a syndrome with different logical effects, if any."""
    # A zero column makes the pair list include the fault-free and single-fault cases.
    columns = [(0, 0)]
    for fault in dem.flattened():
        if fault.type == "error":
            targets = fault.targets_copy()
            columns.append(
                (mask(t.val for t in targets if t.is_relative_detector_id()),
                 mask(t.val for t in targets if t.is_logical_observable_id())))
    nlog = dem.num_observables
    if not 1 <= nlog <= 8:
        raise ValueError("expected one to eight logical witnesses")
    # Use a linear fingerprint to find candidates in O(N²) compact storage.
    # Equal *exact* syndromes necessarily collide. Verify every candidate with
    # the original detector and logical bitsets before attributing an ambiguity.
    rng = np.random.default_rng(81671)
    hashes = rng.bit_generator.random_raw(dem.num_detectors)
    encoded = np.zeros(len(columns), dtype=np.uint64)
    by_hash = defaultdict(list)
    for i, (syndrome, logical) in enumerate(columns):
        h = 0
        while syndrome:
            bit = syndrome & -syndrome
            h ^= int(hashes[bit.bit_length() - 1])
            syndrome ^= bit
        h &= (1 << (64 - nlog)) - 1
        encoded[i] = (h << nlog) | logical
        by_hash[h].append(i)
    size = len(encoded)
    pairs = np.empty(1 + size * (size - 1) // 2, dtype=np.uint64)
    pairs[0] = 0
    start = 1
    for i in range(1, size):
        pairs[start:start + i] = encoded[i] ^ encoded[:i]
        start += i
    pairs.sort()
    for start in range(1, len(pairs), 1_000_000):
        chunk = pairs[start - 1:start + 1_000_000]
        changes = chunk[1:] ^ chunk[:-1]
        for h in np.unique(chunk[1:][(changes > 0) &
                                     (changes < (1 << nlog))] >> nlog):
            seen = {0: (0, [])} if int(h) == 0 else {}
            for i, (a, l) in enumerate(columns):
                for j in by_hash.get(int(h) ^ (int(encoded[i]) >> nlog), ()):
                    if j >= i:
                        continue
                    b, m = columns[j]
                    support = [k - 1 for k in (j, i) if k]
                    label, other = seen.setdefault(a ^ b, (l ^ m, support))
                    if label != l ^ m:
                        return dict(first=other,
                                    second=support,
                                    logical_xor=label ^ l ^ m)
    return None


def collision_bound(dem, witness):
    """Minimum block failure contributed by this undetectable logical flip."""
    indices = set(witness["first"]) ^ set(witness["second"])
    priors = [e.args_copy()[0] for e in dem.flattened() if e.type == "error"]
    probabilities = [priors[i] for i in sorted(indices)]
    # Toggling these columns preserves the syndrome and changes the logical
    # class, for *every* assignment of all other faults. Pair complementary
    # assignments once. Even knowing the other faults costs the smaller mass.
    bound = 0.
    for rest in product((False, True), repeat=len(probabilities) - 1):
        assignment = list(zip((False, *rest), probabilities, strict=True))
        left = prod(p if bit else 1 - p for bit, p in assignment)
        right = prod(1 - p if bit else p for bit, p in assignment)
        bound += min(left, right)
    return bound


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", nargs="+")
    for path in parser.parse_args().dem:
        dem = stim.DetectorErrorModel.from_file(path)
        witness = ambiguity(dem)
        result = {"dem": path, "ambiguity": witness}
        if witness is not None:
            result["block_failure_lower_bound"] = collision_bound(dem, witness)
        print(json.dumps(result))
