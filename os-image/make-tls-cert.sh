#!/usr/bin/env bash
# A certificate for the gateway's HTTPS, made with openssl:
#
#   ./os-image/make-tls-cert.sh OUTDIR [hostname-or-ip ...]
#
# OUTDIR (new, or empty) gets:
#   cert.pem  the gateway's certificate (EC P-256) for localhost, 127.0.0.1,
#             ::1 and the names given (e.g. 10.0.2.15 or airt.lan)
#   key.pem   its private key (PKCS#8), mode 0600: keep it secret
#   ca.pem    the small authority that signed cert.pem: what clients trust
# The authority's own key is thrown away once it has signed, so it can sign
# nothing else. Both are valid 825 days. Run again (into a new OUTDIR) for a
# new certificate; clients then need the new ca.pem. OPENSSL names another
# openssl program.
set -euo pipefail

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ "$#" -ge 1 ] || usage
case "$1" in -h|--help) usage ;; esac
OUT="$1"; shift
OPENSSL="${OPENSSL:-openssl}"
command -v "$OPENSSL" >/dev/null || { echo "error: $OPENSSL not found" >&2; exit 2; }
DAYS=825

# Subject alternative names: localhost and loopback, then each name given.
SAN="DNS:localhost,IP:127.0.0.1,IP:::1"
CN="localhost"
for name in "$@"; do
  case "$name" in
    ''|*[!A-Za-z0-9.:-]*) echo "error: '$name' is not a host name or an IP address" >&2; exit 1 ;;
  esac
  if [[ "$name" =~ ^[0-9]+(\.[0-9]+){3}$ ]] || [[ "$name" == *:* ]]; then
    SAN="$SAN,IP:$name"
  else
    SAN="$SAN,DNS:$name"
  fi
  [ "$CN" != localhost ] || CN="$name"
done

if [ -e "$OUT" ]; then
  [ -d "$OUT" ] || { echo "error: $OUT is not a directory" >&2; exit 1; }
  [ -z "$(ls -A "$OUT")" ] || { echo "error: $OUT is not empty" >&2; exit 1; }
else
  mkdir -p "$OUT"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/airt-tls.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
umask 077

cat > "$WORK/ca.cnf" <<'EOF'
[req]
distinguished_name = dn
[dn]
[ca]
basicConstraints = critical, CA:TRUE, pathlen:0
keyUsage = critical, keyCertSign, cRLSign
subjectKeyIdentifier = hash
EOF
cat > "$WORK/leaf.cnf" <<EOF
[leaf]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = $SAN
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
EOF

ec_key() { "$OPENSSL" genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out "$1" 2>/dev/null; }
ec_key "$WORK/ca.key"
"$OPENSSL" req -x509 -new -key "$WORK/ca.key" -sha256 -days "$DAYS" \
  -subj "/CN=AIRT-OS gateway CA $(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  -config "$WORK/ca.cnf" -extensions ca -out "$WORK/ca.pem"
ec_key "$WORK/key.pem"
"$OPENSSL" req -new -key "$WORK/key.pem" -subj "/CN=$CN" -config "$WORK/ca.cnf" -out "$WORK/leaf.csr"
"$OPENSSL" x509 -req -in "$WORK/leaf.csr" -CA "$WORK/ca.pem" -CAkey "$WORK/ca.key" \
  -set_serial "0x$("$OPENSSL" rand -hex 16)" -sha256 -days "$DAYS" \
  -extfile "$WORK/leaf.cnf" -extensions leaf -out "$WORK/cert.pem" 2>/dev/null
"$OPENSSL" verify -CAfile "$WORK/ca.pem" "$WORK/cert.pem" >/dev/null

cp "$WORK/key.pem" "$OUT/key.pem"
chmod 0600 "$OUT/key.pem"
umask 022
cp "$WORK/cert.pem" "$OUT/cert.pem"
cp "$WORK/ca.pem" "$OUT/ca.pem"
chmod 0644 "$OUT/cert.pem" "$OUT/ca.pem"

cat <<EOF
Made $OUT/cert.pem and $OUT/key.pem (mode 0600), signed by $OUT/ca.pem.
Names: $SAN
Valid until: $("$OPENSSL" x509 -in "$OUT/cert.pem" -noout -enddate | sed 's/^notAfter=//')

The gateway:
  AIRT_GATEWAY_TLS_CERT=$OUT/cert.pem AIRT_GATEWAY_TLS_KEY=$OUT/key.pem airt-gateway
  or on AIRT-OS: ./os-image/make-data-disk.sh ... --tls $OUT, and GATEWAY_TLS=on in the settings.
Clients trust ca.pem (not the system's list), for example:
  curl --cacert $OUT/ca.pem https://127.0.0.1:8443/health
  python: OpenAI(base_url="https://127.0.0.1:8443/v1", api_key=KEY,
                 http_client=httpx.Client(verify="$OUT/ca.pem"))
EOF
