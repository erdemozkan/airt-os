#!/usr/bin/env bash
# TEST ONLY. Makes the certificates and keys in this folder, which the gateway's
# tests use (and nothing else: never use them for a real gateway, their keys are
# public). A CA, then an EC P-256 and an RSA 2048 server certificate for
# localhost and 127.0.0.1, valid 100 years so the tests do not expire.
#
#   ./crates/airt-gateway/tests/data/make.sh
set -euo pipefail
cd "$(dirname "$0")"
OPENSSL="${OPENSSL:-openssl}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-tls-test.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
DAYS=36500
NOTE="TEST ONLY: made by crates/airt-gateway/tests/data/make.sh for the gateway's tests; this key is public, never use it."

cat > "$WORK/ca.cnf" <<'CNF'
[req]
distinguished_name = dn
[dn]
[ca]
basicConstraints = critical, CA:TRUE, pathlen:0
keyUsage = critical, keyCertSign, cRLSign
subjectKeyIdentifier = hash
[leaf]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = DNS:localhost, IP:127.0.0.1
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
CNF

"$OPENSSL" genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$WORK/ca.key" 2>/dev/null
"$OPENSSL" req -x509 -new -key "$WORK/ca.key" -sha256 -days "$DAYS" -subj "/CN=AIRT gateway TEST CA" \
  -config "$WORK/ca.cnf" -extensions ca -out "$WORK/ca.pem"
leaf() { # name keygen-args...
  local name="$1"; shift
  "$OPENSSL" genpkey "$@" -out "$WORK/$name-key.pem" 2>/dev/null
  "$OPENSSL" req -new -key "$WORK/$name-key.pem" -subj "/CN=localhost" -config "$WORK/ca.cnf" -out "$WORK/$name.csr"
  "$OPENSSL" x509 -req -in "$WORK/$name.csr" -CA "$WORK/ca.pem" -CAkey "$WORK/ca.key" -set_serial "0x$("$OPENSSL" rand -hex 16)" \
    -sha256 -days "$DAYS" -extfile "$WORK/ca.cnf" -extensions leaf -out "$WORK/$name-cert.pem" 2>/dev/null
  { echo "$NOTE"; cat "$WORK/$name-key.pem"; } > "$name-key.pem"
  { echo "$NOTE"; cat "$WORK/$name-cert.pem"; } > "$name-cert.pem"
}
leaf ec -algorithm EC -pkeyopt ec_paramgen_curve:P-256
leaf rsa -algorithm RSA -pkeyopt rsa_keygen_bits:2048
{ echo "$NOTE"; cat "$WORK/ca.pem"; } > ca.pem
ls -l
