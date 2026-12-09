---
name: seal-secret
description: Add a secret, add or change a key in a secret, or reseal as SealedSecret manifests in Git, using the cluster public cert stored in this repo. Use for "add a secret", "seal this", "update a secret value", "reseal", or kubeseal.
---

# Seal a secret into Git

Sealing needs only the public cert. No cluster access needed.

- Cert: `sealed-secrets/<cluster>/pub-cert.pem`
- Manifest: `sealed-secrets/<cluster>/<namespace>/<name>.sealedsecret.yaml`

A SealedSecret decrypts only with the same name and namespace on that cluster. Do not rename it.

## Rules

- Never print, log, echo, or commit a plaintext secret. Never write it to a file.
- Pass the value through stdin or a pipe only. If the user pastes a value in chat, use it once and do not repeat it.
- Do not ask for or read the controller private key.
- Commit only `*.sealedsecret.yaml`. Check `git status` and `git diff --cached` for plaintext Secret manifests before every commit.

## Add or change a key

Ask the user to run it with `!` so the value never enters the chat, or read it with `read -rs`.

```bash
S=sealed-secrets/<cluster>; N=<name>; NS=<namespace>
read -rs VALUE; printf '%s' "$VALUE" |
  kubectl create secret generic $N -n $NS --dry-run=client -o yaml --from-file=<KEY>=/dev/stdin |
  kubeseal --cert $S/pub-cert.pem -o yaml --merge-into $S/$NS/$N.sealedsecret.yaml; unset VALUE
```

For a new secret, drop `--merge-into` and redirect to a new file with `> $S/$NS/$N.sealedsecret.yaml`.

## Reseal (new controller key)

- With cluster access: `kubeseal --kubeconfig <file> --re-encrypt -o yaml < old.yaml > new.yaml`. No plaintext needed.
- Without: seal each value again with the step above.
- Stale cert: `kubeseal --kubeconfig <file> --fetch-cert > $S/pub-cert.pem`.

## Finish

1. Run `git diff` and confirm only `encryptedData` changed.
2. Commit with a one-line message. Do not push unless asked.
3. If the file is listed in an overlay `kustomization.yaml`, ArgoCD applies it after merge. Otherwise run `kubectl apply -f <file>`. Check `kubectl -n $NS get secret $N`. Files in overlays that add a name suffix use `--scope namespace-wide` and the name without the suffix.
4. Restart the workload so pods read the new value.
