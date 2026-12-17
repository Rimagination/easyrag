"""Keep checked fields stable when a second read returns a partial answer."""


def merge_fields(first, extra, *, key, valid, signature, allow_new=False):
    """Return rows and ambiguous keys. Never pick the last of two supported values."""
    result = list(first)
    positions = {}
    seen = {}
    conflicts = set()
    for i, row in enumerate(first):
        k = key(row)
        positions.setdefault(k, i)
        if valid(row):
            seen.setdefault(k, set()).add(signature(row))
            if len(seen[k]) > 1:
                conflicts.add(k)
    for row in extra:
        k = key(row)
        if not valid(row) or (k not in positions and not allow_new):
            continue
        value = signature(row)
        if k in seen:
            if value in seen[k]:
                continue
            conflicts.add(k)
            result.append(row)
        elif k in positions:
            result[positions[k]] = row
        else:
            positions[k] = len(result)
            result.append(row)
        seen.setdefault(k, set()).add(value)
    return result, conflicts
