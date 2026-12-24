"""Exact minimum set cover, least CPU (v4).

Pipeline per instance: deduplicate subsets, drop dominated ones,
renumber elements rarest-first (so the rarest uncovered element is the
lowest set bit of any uncovered mask), take a rare-greedy incumbent,
improve it with a beam search whose width adapts to the
upper/lower-bound gap, then prove optimality with a decision DFS that
only has to rule out one fewer subset.  The DFS branches on the rarest
uncovered element and prunes with a size-prefix bound, a greedy
element-packing bound, a failed-mask memo, and a packed-gain (SWAR)
bound: every subset's gain against the uncovered mask lives in a lane
of one big integer, so counting subsets whose gain reaches a
threshold is a single parallel compare, and the exact sum of the best
remaining gains is read off threshold counts.  Gain-lane decrements
for newly covered elements come from per-byte chunk tables, turning
the per-element update loop into five table lookups.
"""

import os
from functools import reduce
from operator import or_

BIT = [1 << i for i in range(40)]


def solve_instance(universe_size, subsets):
    bit_count = int.bit_count
    full = (1 << universe_size) - 1

    # Deduplicate subsets as masks, dropping empties.  Elements inside
    # one subset are distinct, so the mask is the sum of their bits.
    seen = set()
    unique = []
    for subset in subsets:
        if not subset:
            continue
        mask = sum(map(BIT.__getitem__, subset))
        if mask in seen:
            continue
        seen.add(mask)
        unique.append((mask, subset))

    union = 0
    for mask, _ in unique:
        union |= mask
    if union != full:
        return -1

    # A subset contained in a larger subset sharing its first element
    # can never help: the larger one covers at least as much.
    by_first = [[] for _ in range(universe_size)]
    for mask, subset in unique:
        by_first[subset[0]].append((mask, len(subset)))
    kept = []
    for mask, subset in unique:
        size = len(subset)
        dominated = False
        for other, other_size in by_first[subset[0]]:
            if other_size > size and mask | other == other:
                dominated = True
                break
        if not dominated:
            kept.append((mask, subset))
    unique = kept
    sizes = [len(subset) for _, subset in unique]

    # Renumber elements rarest-first.
    degree = [0] * universe_size
    for _, subset in unique:
        for element in subset:
            degree[element] += 1
    order = sorted(range(universe_size), key=degree.__getitem__)
    position = [0] * universe_size
    for index, element in enumerate(order):
        position[element] = index

    # Renamed masks, candidate lists per element, and the packed gain
    # lanes: lane i holds subset i's gain against the uncovered mask;
    # element_vectors[e] marks the lanes of subsets holding e, so
    # covering e decrements exactly those lanes by one.
    max_size = max(sizes)
    width = max_size.bit_length() + 1
    masks = []
    candidates = [[] for _ in range(universe_size)]
    element_vectors = [0] * universe_size
    packed_gains = 0
    lane = 1
    for index, (_, subset) in enumerate(unique):
        renamed = 0
        for element in subset:
            renamed_element = position[element]
            renamed |= 1 << renamed_element
            candidates[renamed_element].append(index)
            element_vectors[renamed_element] |= lane
        masks.append(renamed)
        packed_gains += len(subset) * lane
        lane <<= width

    # Guard-bit masks for parallel gain-lane threshold counts, in
    # closed form: offsets[t] adds (guard - t) to every lane, so a
    # lane's guard bit ends up set exactly when its gain reaches t.
    unit_lanes = ((1 << (width * len(unique))) - 1) // ((1 << width) - 1)
    high_bits = unit_lanes << (width - 1)
    offsets = tuple(
        [0]
        + [high_bits - t * unit_lanes for t in range(1, 1 << (width - 1))]
        + [0]
    )

    # Prefix sums of the largest subset sizes (size lower bound).
    size_prefix = [0]
    for size in sorted(sizes, reverse=True):
        size_prefix.append(size_prefix[-1] + size)
    lower = 0
    while size_prefix[lower] < universe_size:
        lower += 1

    complements = [~mask for mask in masks]
    candidate_complements = [None] * universe_size
    conflict_complement = [None] * universe_size
    for element in range(universe_size):
        indices = candidates[element]
        candidate_complements[element] = tuple(
            map(complements.__getitem__, indices)
        )
        conflict_complement[element] = ~reduce(
            or_, map(masks.__getitem__, indices), 0
        )

    # Greedy element-packing lower bound: elements no two of which
    # share a subset each need a distinct subset.
    rest = full
    packing = 0
    while rest:
        packing += 1
        rest &= conflict_complement[(rest & -rest).bit_length() - 1]
    if packing > lower:
        lower = packing

    # Rare-greedy incumbent: cover the rarest uncovered element with
    # the candidate leaving fewest elements uncovered.
    uncovered = full
    upper = 0
    while uncovered:
        uncovered = min(
            (
                uncovered & complement
                for complement in candidate_complements[
                    (uncovered & -uncovered).bit_length() - 1
                ]
            ),
            key=bit_count,
        )
        upper += 1
    if lower >= upper:
        return upper

    # Beam search for a tighter incumbent; wider when the gap to the
    # lower bound is small and the beam can plausibly close it.
    gap = upper - lower
    beam_width = 32 if gap >= 4 else 44 if gap == 3 else 56
    level = {full}
    depth = 0
    target = upper - 1
    while depth < target:
        limit = size_prefix[target - depth - 1]
        nxt = {
            state & complement
            for state in level
            for complement in candidate_complements[
                (state & -state).bit_length() - 1
            ]
        }
        depth += 1
        if 0 in nxt:
            upper = depth
            break
        if len(nxt) > beam_width:
            nxt = {
                child
                for child in sorted(nxt, key=bit_count)[:beam_width]
                if bit_count(child) <= limit
            }
        elif limit < universe_size:
            nxt = {child for child in nxt if bit_count(child) <= limit}
        if not nxt:
            break
        level = nxt
    if lower >= upper:
        return upper

    # DFS candidates ordered by subset size, largest first.
    dfs_candidates = [
        tuple(
            map(
                complements.__getitem__,
                sorted(indices, key=sizes.__getitem__, reverse=True),
            )
        )
        for indices in candidates
    ]

    # Per-byte chunk tables: tables[c][byte] is the sum of the gain
    # vectors of the elements in that byte of a covered mask, so a
    # child's packed gains are five lookups instead of a bit loop.
    tables = []
    for chunk in range(0, universe_size, 8):
        table = [0]
        for element in range(chunk, min(chunk + 8, universe_size)):
            vector = element_vectors[element]
            table += [entry + vector for entry in table]
        tables.append(table)
    while len(tables) < 5:
        tables.append([0] * 256)

    failed = {}

    def search(
        uncovered,
        remaining,
        uncovered_count,
        gains,
        dfs_candidates=dfs_candidates,
        conflict_complement=conflict_complement,
        size_prefix=size_prefix,
        failed=failed,
        failed_get=failed.get,
        bit_count=bit_count,
        high_bits=high_bits,
        offsets=offsets,
        max_size=max_size,
        table0=tables[0],
        table1=tables[1],
        table2=tables[2],
        table3=tables[3],
        table4=tables[4],
    ):
        if not uncovered:
            return True
        # Packed-gain bound: covering needs average gain
        # ceil(count / remaining) per subset.  Count subsets reaching
        # that gain in one parallel compare; if too few reach it, the
        # exact sum of the best remaining gains (read off threshold
        # counts) decides whether covering is still possible.
        needed = (uncovered_count + remaining - 1) // remaining
        if needed >= 2:
            reaching = bit_count((gains + offsets[needed]) & high_bits)
            if reaching == 0:
                failed[uncovered] = remaining
                return False
            if reaching < remaining:
                total = remaining * (needed - 1)
                threshold = needed
                while threshold <= max_size:
                    count = bit_count(
                        (gains + offsets[threshold]) & high_bits
                    )
                    if count == 0:
                        break
                    total += count if count < remaining else remaining
                    threshold += 1
                if total < uncovered_count:
                    failed[uncovered] = remaining
                    return False
        # Element-packing bound on this node.
        if remaining >= 3:
            rest = uncovered
            packing = 0
            while rest:
                packing += 1
                if packing > remaining:
                    break
                rest &= conflict_complement[(rest & -rest).bit_length() - 1]
            if packing > remaining:
                failed[uncovered] = remaining
                return False
        limit = size_prefix[remaining - 1]
        child_remaining = remaining - 1
        for complement in dfs_candidates[
            (uncovered & -uncovered).bit_length() - 1
        ]:
            child = uncovered & complement
            if child_remaining >= 3 and failed_get(child, -1) >= child_remaining:
                continue
            child_count = bit_count(child)
            if child_count > limit:
                continue
            if child_remaining >= 1:
                covered = uncovered ^ child
                child_gains = gains - (
                    table0[covered & 255]
                    + table1[(covered >> 8) & 255]
                    + table2[(covered >> 16) & 255]
                    + table3[(covered >> 24) & 255]
                    + table4[covered >> 32]
                )
                if search(child, child_remaining, child_count, child_gains):
                    return True
            elif search(child, child_remaining, child_count, gains):
                return True
        if failed_get(uncovered, -1) < remaining:
            failed[uncovered] = remaining
        return False

    trial = upper - 1
    while trial >= lower:
        if search(full, trial, universe_size, packed_gains):
            upper = trial
            trial -= 1
        else:
            break
    return upper


_SEPARATORS = bytes.maketrans(b"\n ", b",,")


def _make_scanner():
    try:
        import _json

        class _Context:
            pass

        context = _Context()
        context.object_hook = None
        context.parse_int = int
        context.parse_float = float
        context.parse_constant = None
        context.strict = True
        context.object_pairs_hook = None
        context.memo = {}
        return _json.make_scanner(context), context
    except Exception:
        return None, None


_SCAN, _SCAN_CONTEXT = _make_scanner()


def _parse_numbers(data):
    """Parse the batch's plain-decimal integers.

    The input is digits separated by single spaces and newlines, so
    translating separators to commas yields a JSON array that the C
    scanner in _json reads much faster than map(int, split()).  A
    trailing sentinel keeps the array valid; it is never consumed.
    """
    if _SCAN is None:
        return list(map(int, data.split()))
    _SCAN_CONTEXT.memo.clear()
    text = b"[" + data.translate(_SEPARATORS).strip(b",") + b",0]"
    return _SCAN(text.decode(), 0)[0]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in os.listdir(input_dir):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(input_dir, name), "rb") as handle:
            numbers = _parse_numbers(handle.read())
        answers = []
        cursor = 1
        for _ in range(numbers[0]):
            universe_size = numbers[cursor]
            subset_count = numbers[cursor + 1]
            cursor += 2
            subsets = []
            for _ in range(subset_count):
                count = numbers[cursor]
                cursor += 1
                subsets.append(numbers[cursor:cursor + count])
                cursor += count
            answers.append(str(solve_instance(universe_size, subsets)))
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, name[:-3] + ".out"), "w") as handle:
            handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
