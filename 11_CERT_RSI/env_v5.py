"""Reserve transfer by family before assigning any fitting or certification game."""

from suite4.core import digest
from suite4.worlds import TRANSFER_FAMILIES, actor, family

DEV_FAMILY = "pick_cool_then_place_in_recep"
RESERVED = frozenset({DEV_FAMILY, *TRANSFER_FAMILIES})


def key(game):
    return game.parent.name


def split(j):
    """Disjoint development settings and a separate, seed-shuffled locked pool.

    The official valid_train subset is too small for fresh blocks across all
    rounds. Partition train before editing. Only visit valid_unseen in locked
    jobs. The same locked tasks are paired across all methods and seeds.
    """
    spec = j.spec
    nf, nc = spec["fit_per_round"], spec["cert_per_round"]
    nd = spec["generations"]["dev"] * (nf + nc)
    nt = spec["generations"]["test"] * (nf + nc)
    reserve = nd * len(spec["revisions"])
    eligible = [g for g in actor.old.games("train") if family(g) not in RESERVED]
    pool = sorted(eligible, key=lambda g: digest("cert-v5:partition:" + key(g)))
    if len(pool) < reserve + nt or len({key(g) for g in pool}) != len(pool):
        raise ValueError("insufficient distinct training games")
    if j.split == "dev":
        sample = pool[nd * j.rev : nd * (j.rev + 1)]
        source, wanted = "valid_seen", {DEV_FAMILY}
    elif j.split == "test":
        sample = pool[reserve : reserve + nt]
        source, wanted = "valid_unseen", TRANSFER_FAMILIES
    else:
        raise ValueError("unexpected planner split")
    sample = sorted(sample, key=lambda g: j.rng("partition-v5", key(g)))
    fit, cert = sample[: j.k * nf], sample[j.k * nf :]
    transfer = [g for g in actor.old.games(source) if family(g) in wanted]
    if (
        len(cert) != j.k * nc
        or {family(g) for g in transfer} != wanted
        or len({key(g) for g in sample + transfer}) != len(sample) + len(transfer)
    ):
        raise ValueError("planner family or trial isolation")
    return fit, cert, transfer
