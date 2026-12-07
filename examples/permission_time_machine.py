#!/usr/bin/env python3
"""
Real-world Case #5: Enterprise IAM / RBAC Permission Time Machine (dnads CLI + BitDeltaSet).

Models 1,500 consecutive IAM policy deployments across 2,048 named `(role:service:action)`
entitlements, with realistic daily churn (1-3 grants/revokes per deploy) plus 3 injected
real-world security incidents:
  - deploy_0412: Accidental wildcard grant (intern-group granted 140 prod permissions!)
  - deploy_0413: Emergency hotfix revoking the accidental grants
  - deploy_0985: Misconfigured Terraform module revoking 95 svc-payments permissions
  - deploy_1250: Policy rollback branching from pre-incident deploy_0984

Imports into `/tmp/iam_policy.dnad` (`BitDeltaSet`) and runs `dnads` CLI commands:
  - `dnads stats`
  - `dnads anomaly --mode parent --top 6` (catches mass privilege escalation & revocation instantly)
  - `dnads drift --top 6` (surfaces largest policy shocks)
  - `dnads compare deploy_0411 deploy_0412 --top-diffs 8` (exact pre/post deploy entitlement diff)
  - `dnads search deploy_1250 --top 5` (finds historical policies closest to the rollback)
"""

import json
import os
import random
import subprocess
import sys

ROLES = [
    "svc-payments", "svc-billing", "svc-auth", "svc-search", "svc-analytics",
    "eng-backend", "eng-sre", "eng-data", "support-l2", "intern-group",
    "qa-runner", "ci-deployer", "audit-ro", "ml-trainer", "sec-ops", "fin-ops",
]
SERVICES = [
    "prod-db", "ledger-api", "kms-vault", "s3-pii", "kafka-orders",
    "redis-session", "k8s-prod", "iam-admin", "billing-stripe", "metrics-tsdb",
    "feature-store", "ci-secrets", "cdn-edge", "audit-logs", "crm-sync", "ml-registry",
]
ACTIONS = ["read", "write", "delete", "admin", "list", "rotate", "export", "impersonate"]


def main():
    jsonl_path = "/tmp/iam_policy.jsonl"
    dnad_path = "/tmp/iam_policy.dnad"
    n_deploys = 1500
    rng = random.Random(2026)

    # 16 roles x 16 services x 8 actions = 2,048 named permissions
    perms = [f"{r}:{s}:{a}" for r in ROLES for s in SERVICES for a in ACTIONS]
    dim = len(perms)
    assert dim == 2048

    intern_prod_ids = [
        i for i, p in enumerate(perms)
        if p.startswith("intern-group:") and (":write" in p or ":delete" in p or ":admin" in p or ":prod-" in p or ":kms-" in p or ":iam-" in p)
    ]
    payments_ids = [i for i, p in enumerate(perms) if p.startswith("svc-payments:")]

    # Initial baseline state: ~35% of entitlements granted
    state = [1 if rng.random() < 0.35 else 0 for _ in range(dim)]
    for i in intern_prod_ids:
        state[i] = 0
    for i in payments_ids:
        state[i] = 1

    print(f"Generating {n_deploys:,} IAM policy deployments x {dim:,} named entitlements...")
    with open(jsonl_path, "w") as f:
        # Root baseline snapshot
        f.write(json.dumps({
            "label": "deploy_0000",
            "note": "Initial enterprise RBAC baseline",
            "dim_names": perms,
            "base": state,
        }) + "\n")

        prev_label = "deploy_0000"
        saved_0984 = None

        for step in range(1, n_deploys):
            label = f"deploy_{step:04d}"
            parent = prev_label
            note = "Routine IAM change"
            edits = {}

            if step == 412:
                note = "INCIDENT: PR #4821 wildcard role template bug (intern-group)"
                for idx in intern_prod_ids[:70]:
                    if state[idx] == 0:
                        state[idx] = 1
                        edits[perms[idx]] = 1
            elif step == 413:
                note = "HOTFIX: revert PR #4821 intern-group wildcard grants"
                for idx in intern_prod_ids[:70]:
                    if state[idx] == 1:
                        state[idx] = 0
                        edits[perms[idx]] = 0
            elif step == 985:
                note = "INCIDENT: Terraform state drift revokes svc-payments access"
                for idx in payments_ids[:95]:
                    if state[idx] == 1:
                        state[idx] = 0
                        edits[perms[idx]] = 0
            elif step == 986:
                note = "HOTFIX: restore svc-payments entitlements"
                for idx in payments_ids[:95]:
                    if state[idx] == 0:
                        state[idx] = 1
                        edits[perms[idx]] = 1
            elif step == 1250 and saved_0984 is not None:
                # Branch rollback straight from deploy_0984 (non-linear DAG!)
                parent = "deploy_0984"
                note = "Audit rollback branch from pre-incident deploy_0984"
                state = list(saved_0984)
                idx = rng.randrange(dim)
                state[idx] ^= 1
                edits[perms[idx]] = state[idx]
            else:
                k = rng.choice([1, 1, 2, 2, 3])
                for _ in range(k):
                    idx = rng.randrange(dim)
                    state[idx] ^= 1
                    edits[perms[idx]] = state[idx]

            if step == 984:
                saved_0984 = list(state)

            f.write(json.dumps({
                "label": label,
                "parent": parent,
                "note": note,
                "edits": edits,
            }) + "\n")
            prev_label = label

    dnads_bin = os.path.join(os.path.dirname(__file__), "..", "target", "release", "dnads")
    if not os.path.exists(dnads_bin):
        dnads_bin = "dnads"

    cmds = [
        [dnads_bin, "import", "jsonl", jsonl_path, "--kind", "bitset", "--out", dnad_path],
        [dnads_bin, "stats", dnad_path],
        [dnads_bin, "anomaly", dnad_path, "--mode", "parent", "--top", "6"],
        [dnads_bin, "drift", dnad_path, "--top", "6"],
        [dnads_bin, "compare", dnad_path, "deploy_0411", "deploy_0412", "--top-diffs", "8"],
        [dnads_bin, "search", dnad_path, "deploy_1250", "--top", "5"],
    ]
    for cmd in cmds:
        print(f"$ {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print()


if __name__ == "__main__":
    main()
