"""Deterministic per-launch queue addresses, isolated from previous attempts."""

from opcr_full.paths import path, relative


def layout(cfg, session):
    import re

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", session):
        raise ValueError("Invalid launch session")
    root = path(cfg["run"]["directory"]) / "services" / session
    policies, reference, trainer = [], None, None
    nodes = {}
    for node in cfg["cluster"]["nodes"]:
        local = {"policy": [], "judge": [], "reference": [], "trainer": []}
        for role, devices in node["devices"].items():
            if role == "trainer" and devices:
                trainer = root / node["name"] / "trainer"
                local[role].append((devices, trainer))
            elif role == "judge":
                for gpu in devices:
                    local[role].append((gpu, root / "judge"))
            else:
                for gpu in devices:
                    directory = root / node["name"] / f"{role}_{gpu}"
                    local[role].append((gpu, directory))
                    if role == "policy":
                        policies.append(directory)
                    elif role == "reference":
                        reference = directory
        nodes[node["name"]] = local
    return {
        "root": root,
        "policies": policies,
        "reference": reference,
        "trainer": trainer,
        "judge": root / "judge",
        "nodes": nodes,
    }
