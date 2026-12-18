from suite4.worlds import evolution, tasks


def split(j):
    fit = evolution("train")[: 12 * j.k]
    cert = evolution("valid_train")[: 16 * j.k]
    transfer = tasks(j)
    if (
        len(fit) != 12 * j.k
        or len(cert) != 16 * j.k
        or len({g.parent.name for g in fit + cert + transfer})
        != len(fit + cert + transfer)
    ):
        raise ValueError("transfer isolation")
    return fit, cert, transfer
