#!/bin/sh
# Offline tests for scripts/install.sh (plan task I17).
#
# Every case runs the bootstrap against a mock `curl` (and mock `uname`
# and `id`) placed first on PATH, so no test touches the network. The
# served release archive is a disposable ZIP whose `bin/hermes-agent`
# is a sentinel shell script: it records its argv and umask to
# "$FIXTURE_RECORD". "Never executed" is asserted as "record absent".
#
# Every temporary path contains a space, so quoting defects in the
# bootstrap fail loudly here.
#
# Usage: sh scripts/tests/install-sh.sh
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$HERE/../install.sh"
VERSION=1.2.3
TARGET=x86_64-unknown-linux-gnu
ASSET="hermes-agent-rs-$VERSION-$TARGET.zip"
LATEST="https://github.com/michelabboud/hermes-agent-rs/releases/latest/download"

PASSED=0
FAILED=0
SKIPPED=0

ROOT=$(mktemp -d "${TMPDIR:-/tmp}/install sh tests.XXXXXX")
cleanup_root() {
    rm -rf -- "$ROOT"
}
trap cleanup_root EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# --- helpers --------------------------------------------------------------

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum <"$1" | cut -d' ' -f1
    else
        shasum -a 256 <"$1" | cut -d' ' -f1
    fi
}

fail() {
    printf '    assertion failed: %s\n' "$*" >&2
    return 1
}

# Write the mock tools into "$1/bin".
write_mocks() {
    mkdir -p "$1/bin"
    cat >"$1/bin/curl" <<'MOCK'
#!/bin/sh
# Mock curl: logs argv, serves files from $MOCK_SERVE_DIR by URL
# basename, writes a header dump, honours --fail semantics (exit 22).
set -eu
{
    printf '%s\n' '--- invocation'
    for arg in "$@"; do printf '%s\n' "$arg"; done
} >>"$MOCK_CURL_LOG"
out='' headers='' url='' max=''
while [ $# -gt 0 ]; do
    case $1 in
        --output|-o) out=$2; shift 2 ;;
        --dump-header|-D) headers=$2; shift 2 ;;
        --max-filesize) max=$2; shift 2 ;;
        --proto|--proto-redir|--connect-timeout|--max-time|--max-redirs|--speed-limit|--speed-time) shift 2 ;;
        https://*|http://*) url=$1; shift ;;
        *) shift ;;
    esac
done
name=${url##*/}
src="$MOCK_SERVE_DIR/$name"
if [ ! -f "$src" ]; then
    printf 'curl: (22) The requested URL returned error: 404\n' >&2
    exit 22
fi
size=$(wc -c <"$src" | tr -d ' \t\n')
if [ -n "$max" ] && [ "$size" -gt "$max" ] && [ -z "${MOCK_IGNORE_MAX_FILESIZE:-}" ]; then
    printf 'curl: (63) Maximum file size exceeded\n' >&2
    exit 63
fi
length=$((size + ${MOCK_CONTENT_LENGTH_DELTA:-0}))
if [ -n "$headers" ]; then
    printf 'HTTP/2 302\r\nlocation: https://objects.example/x\r\ncontent-length: 0\r\n\r\n' >"$headers"
    printf 'HTTP/2 200\r\ncontent-length: %s\r\n\r\n' "$length" >>"$headers"
fi
cat <"$src" >"$out"
MOCK
    cat >"$1/bin/uname" <<'MOCK'
#!/bin/sh
case ${1:-} in
    -s) printf '%s\n' "${MOCK_UNAME_S:-Linux}" ;;
    -m) printf '%s\n' "${MOCK_UNAME_M:-x86_64}" ;;
    *) printf '%s\n' "${MOCK_UNAME_S:-Linux}" ;;
esac
MOCK
    cat >"$1/bin/id" <<'MOCK'
#!/bin/sh
if [ "${1:-}" = -u ]; then printf '%s\n' "${MOCK_UID:-1000}"; exit 0; fi
exec /usr/bin/env -i PATH=/usr/bin:/bin id "$@"
MOCK
    # A host without sha256sum (macOS) gets one backed by shasum; the
    # Linux code path of the bootstrap is what these fixtures exercise.
    if ! command -v sha256sum >/dev/null 2>&1; then
        cat >"$1/bin/sha256sum" <<'MOCK'
#!/bin/sh
shasum -a 256 "$@"
MOCK
    fi
    chmod 0755 "$1/bin/"*
}

# Build a bundle-shaped ZIP at "$2" whose bin/hermes-agent is the
# sentinel. Stage under "$1".
make_zip() {
    stage="$1/stage"
    mkdir -p "$stage/bin" "$stage/share"
    cat >"$stage/bin/hermes-agent" <<'SENTINEL'
#!/bin/sh
: >"$FIXTURE_RECORD"
printf 'umask=%s\n' "$(umask)" >>"$FIXTURE_RECORD"
for arg in "$@"; do printf '%s\n' "$arg" >>"$FIXTURE_RECORD"; done
exit "${FIXTURE_EXIT:-0}"
SENTINEL
    printf 'launcher\n' >"$stage/bin/hermes-launcher"
    printf 'license\n' >"$stage/share/LICENSE"
    chmod 0755 "$stage/bin/hermes-agent" "$stage/bin/hermes-launcher"
    (cd "$stage" && zip -q -X -D -r "$2" bin share)
}

# Fresh case directory: mocks, served dir with the ZIP, HOME, TMPDIR.
# Sets CASE, SERVE, ZIP, ZIP_SHA, RECORD, CURL_LOG, CASE_TMP.
new_case() {
    CASE=$(mktemp -d "$ROOT/case $1.XXXXXX")
    SERVE="$CASE/served files"
    CASE_TMP="$CASE/tmp root"
    mkdir -p "$SERVE" "$CASE/home dir" "$CASE_TMP"
    write_mocks "$CASE"
    ZIP="$SERVE/$ASSET"
    make_zip "$CASE" "$ZIP"
    ZIP_SHA=$(sha256_of "$ZIP")
    RECORD="$CASE/sentinel record"
    CURL_LOG="$CASE/curl log"
    : >"$CURL_LOG"
}

write_sums() {
    printf '%s\n' "$@" >"$SERVE/SHA256SUMS"
}

# Run the bootstrap with the case's environment; sets RC, OUT, ERR.
run_install() {
    RC=0
    env PATH="$CASE/bin:$PATH" HOME="$CASE/home dir" TMPDIR="$CASE_TMP" \
        MOCK_SERVE_DIR="$SERVE" MOCK_CURL_LOG="$CURL_LOG" \
        FIXTURE_RECORD="$RECORD" \
        sh "$SCRIPT" "$@" >"$CASE/stdout" 2>"$CASE/stderr" || RC=$?
    OUT=$(cat "$CASE/stdout")
    ERR=$(cat "$CASE/stderr")
}

assert_rc() {
    [ "$RC" -eq "$1" ] || fail "exit status $RC, expected $1; stderr: $ERR"
}

assert_not_executed() {
    [ ! -e "$RECORD" ] || fail "sentinel executed: $(cat "$RECORD")"
}

assert_err_contains() {
    case $ERR in
        *"$1"*) ;;
        *) fail "stderr lacks '$1'; stderr: $ERR" ;;
    esac
}

assert_out_contains() {
    case $OUT in
        *"$1"*) ;;
        *) fail "stdout lacks '$1'; stdout: $OUT" ;;
    esac
}

assert_tmp_clean() {
    leftover=$(ls -A "$CASE_TMP")
    [ -z "$leftover" ] || fail "temp root not cleaned: $leftover"
}

assert_no_network() {
    [ ! -s "$CURL_LOG" ] || fail "curl was invoked: $(cat "$CURL_LOG")"
}

# Assert the sentinel ran with exactly the expected argv. $1 is the
# expected prefix, $2 the expected bundle basename.
assert_ran_with() {
    [ -f "$RECORD" ] || fail "sentinel never ran"
    line_no=0
    bundle=''
    while IFS= read -r line; do
        line_no=$((line_no + 1))
        case $line_no in
            1) [ "$line" = "umask=0077" ] || fail "child umask: $line" ;;
            2) [ "$line" = install ] || fail "argv[1]=$line" ;;
            3) [ "$line" = --bundle ] || fail "argv[2]=$line" ;;
            4) bundle=$line ;;
            5) [ "$line" = --sha256 ] || fail "argv[4]=$line" ;;
            6) [ "$line" = "$ZIP_SHA" ] || fail "argv[5]=$line" ;;
            7) [ "$line" = --prefix ] || fail "argv[6]=$line" ;;
            8) [ "$line" = "$1" ] || fail "argv[7]=$line, expected $1" ;;
            *) fail "extra argv: $line" ;;
        esac
    done <"$RECORD"
    [ "$line_no" -eq 8 ] || fail "argv had $((line_no - 1)) entries, expected 7"
    case $bundle in
        "$CASE_TMP"/*/"$2") ;;
        *) fail "bundle '$bundle' is not the private copy under '$CASE_TMP'" ;;
    esac
}

run_test() {
    name=$1
    shift
    # `set -e` is ignored inside an `if` condition or an AND-OR list,
    # subshells included, so the case runs as a plain command.
    set +e
    (
        set -e
        "$@"
    )
    case_rc=$?
    set -e
    if [ "$case_rc" -eq 0 ]; then
        PASSED=$((PASSED + 1))
        printf 'ok   - %s\n' "$name"
    else
        FAILED=$((FAILED + 1))
        printf 'FAIL - %s\n' "$name"
    fi
}

skip_test() {
    SKIPPED=$((SKIPPED + 1))
    printf 'skip - %s (%s)\n' "$1" "$2"
}

# --- cases ----------------------------------------------------------------

t_syntax() {
    [ -f "$SCRIPT" ] || fail "missing $SCRIPT"
    sh -n "$SCRIPT" || fail "sh -n failed"
}

t_remote_success_prefix_with_spaces() {
    new_case success
    write_sums "$ZIP_SHA  $ASSET" \
        "$(printf '%064d' 0)  hermes-agent-rs-$VERSION-aarch64-apple-darwin.zip"
    prefix="$CASE/my prefix/hermes agent"
    run_install --prefix "$prefix"
    assert_rc 0
    assert_ran_with "$prefix" "$ASSET"
    assert_out_contains "$prefix/bin"
    assert_out_contains "hermes-agent setup"
    assert_out_contains "hermes-agent gateway install"
    assert_tmp_clean
    grep -Fx -- "$LATEST/SHA256SUMS" "$CURL_LOG" >/dev/null || fail "SHA256SUMS URL not fetched"
    grep -Fx -- "$LATEST/$ASSET" "$CURL_LOG" >/dev/null || fail "asset URL not fetched"
    [ "$(grep -c -Fx -- '=https' "$CURL_LOG")" -eq 4 ] || fail "HTTPS-only proto/redir flags missing"
    grep -Fx -- '--proto-redir' "$CURL_LOG" >/dev/null || fail "--proto-redir missing"
    grep -Fx -- '65536' "$CURL_LOG" >/dev/null || fail "SHA256SUMS size cap missing"
    grep -Fx -- '536870912' "$CURL_LOG" >/dev/null || fail "archive size cap missing"
}

t_remote_default_prefix_home_with_spaces() {
    new_case default
    write_sums "$ZIP_SHA  $ASSET"
    run_install
    assert_rc 0
    assert_ran_with "$CASE/home dir/.local/share/hermes-agent-rs" "$ASSET"
    assert_out_contains "$CASE/home dir/.local/share/hermes-agent-rs/bin"
    assert_tmp_clean
}

t_child_exit_status_preserved() {
    new_case exitstatus
    write_sums "$ZIP_SHA  $ASSET"
    RC=0
    env PATH="$CASE/bin:$PATH" HOME="$CASE/home dir" TMPDIR="$CASE_TMP" \
        MOCK_SERVE_DIR="$SERVE" MOCK_CURL_LOG="$CURL_LOG" \
        FIXTURE_RECORD="$RECORD" FIXTURE_EXIT=7 \
        sh "$SCRIPT" >/dev/null 2>&1 || RC=$?
    [ "$RC" -eq 7 ] || fail "exit status $RC, expected the child's 7"
    [ -f "$RECORD" ] || fail "sentinel never ran"
    assert_tmp_clean
}

t_missing_sum_line() {
    new_case missing
    write_sums "$ZIP_SHA  hermes-agent-rs-$VERSION-aarch64-apple-darwin.zip"
    run_install
    assert_rc 1
    assert_err_contains "no SHA256SUMS line"
    assert_not_executed
    if grep -Fx -- "$LATEST/$ASSET" "$CURL_LOG" >/dev/null; then
        fail "archive fetched without a sum line"
    fi
    assert_tmp_clean
}

t_duplicate_sum_line() {
    new_case duplicate
    write_sums "$ZIP_SHA  $ASSET" "$ZIP_SHA  $ASSET"
    run_install
    assert_rc 1
    assert_err_contains "2 SHA256SUMS lines"
    assert_not_executed
    assert_tmp_clean
}

t_duplicate_sum_line_other_version() {
    new_case duplicate2
    write_sums "$ZIP_SHA  $ASSET" "$ZIP_SHA  hermes-agent-rs-1.2.4-$TARGET.zip"
    run_install
    assert_rc 1
    assert_err_contains "2 SHA256SUMS lines"
    assert_not_executed
}

t_wrong_digest_never_executes() {
    new_case wronghash
    wrong=$(printf '%s' "$ZIP_SHA" | tr '0-9a-f' '1-9a-f0')
    write_sums "$wrong  $ASSET"
    run_install
    assert_rc 1
    assert_err_contains "SHA-256 mismatch"
    assert_err_contains "rerun"
    assert_not_executed
    assert_tmp_clean
}

t_uppercase_digest_rejected() {
    new_case upper
    write_sums "$(printf '%s' "$ZIP_SHA" | tr 'a-f' 'A-F')  $ASSET"
    run_install
    assert_rc 1
    assert_err_contains "64 lowercase hexadecimal"
    assert_not_executed
}

t_prerelease_version_rejected() {
    new_case prerelease
    write_sums "$ZIP_SHA  hermes-agent-rs-1.2.3-rc.1-$TARGET.zip"
    run_install
    assert_rc 1
    assert_err_contains "not a stable"
    assert_not_executed
}

t_leading_zero_version_rejected() {
    new_case leadingzero
    write_sums "$ZIP_SHA  hermes-agent-rs-01.2.3-$TARGET.zip"
    run_install
    assert_rc 1
    assert_err_contains "not a stable"
    assert_not_executed
}

t_unsupported_arch() {
    new_case arch
    write_sums "$ZIP_SHA  $ASSET"
    RC=0
    env PATH="$CASE/bin:$PATH" HOME="$CASE/home dir" TMPDIR="$CASE_TMP" \
        MOCK_SERVE_DIR="$SERVE" MOCK_CURL_LOG="$CURL_LOG" \
        FIXTURE_RECORD="$RECORD" MOCK_UNAME_M=riscv64 \
        sh "$SCRIPT" >"$CASE/stdout" 2>"$CASE/stderr" || RC=$?
    ERR=$(cat "$CASE/stderr")
    assert_rc 1
    assert_err_contains "Linux riscv64"
    assert_err_contains "x86_64-unknown-linux-gnu"
    assert_err_contains "aarch64-apple-darwin"
    assert_err_contains "x86_64-apple-darwin"
    assert_no_network
    assert_not_executed
}

t_unsupported_os() {
    new_case os
    RC=0
    env PATH="$CASE/bin:$PATH" HOME="$CASE/home dir" TMPDIR="$CASE_TMP" \
        MOCK_SERVE_DIR="$SERVE" MOCK_CURL_LOG="$CURL_LOG" \
        FIXTURE_RECORD="$RECORD" MOCK_UNAME_S=FreeBSD MOCK_UNAME_M=amd64 \
        sh "$SCRIPT" >"$CASE/stdout" 2>"$CASE/stderr" || RC=$?
    ERR=$(cat "$CASE/stderr")
    assert_rc 1
    assert_err_contains "FreeBSD amd64"
    assert_no_network
}

t_root_refused() {
    new_case root
    RC=0
    env PATH="$CASE/bin:$PATH" HOME="$CASE/home dir" TMPDIR="$CASE_TMP" \
        MOCK_SERVE_DIR="$SERVE" MOCK_CURL_LOG="$CURL_LOG" \
        FIXTURE_RECORD="$RECORD" MOCK_UID=0 \
        sh "$SCRIPT" >"$CASE/stdout" 2>"$CASE/stderr" || RC=$?
    ERR=$(cat "$CASE/stderr")
    assert_rc 1
    assert_err_contains "root"
    assert_no_network
    assert_not_executed
}

t_asset_absent_latest_changed() {
    new_case absent
    write_sums "$ZIP_SHA  $ASSET"
    mv -- "$ZIP" "$CASE/withdrawn.zip"
    run_install
    assert_rc 1
    assert_err_contains "rerun"
    assert_not_executed
    assert_tmp_clean
}

t_content_length_mismatch() {
    new_case contentlength
    write_sums "$ZIP_SHA  $ASSET"
    RC=0
    env PATH="$CASE/bin:$PATH" HOME="$CASE/home dir" TMPDIR="$CASE_TMP" \
        MOCK_SERVE_DIR="$SERVE" MOCK_CURL_LOG="$CURL_LOG" \
        FIXTURE_RECORD="$RECORD" MOCK_CONTENT_LENGTH_DELTA=5 \
        sh "$SCRIPT" >"$CASE/stdout" 2>"$CASE/stderr" || RC=$?
    ERR=$(cat "$CASE/stderr")
    assert_rc 1
    assert_err_contains "Content-Length"
    assert_not_executed
}

t_oversized_sums_post_check() {
    new_case oversized
    {
        printf '%s  %s\n' "$ZIP_SHA" "$ASSET"
        i=0
        # ~78 bytes per line: 1000 lines is well over the 65536 cap.
        while [ "$i" -lt 1000 ]; do
            printf '%064d  padding-%d\n' 0 "$i"
            i=$((i + 1))
        done
    } >"$SERVE/SHA256SUMS"
    RC=0
    env PATH="$CASE/bin:$PATH" HOME="$CASE/home dir" TMPDIR="$CASE_TMP" \
        MOCK_SERVE_DIR="$SERVE" MOCK_CURL_LOG="$CURL_LOG" \
        FIXTURE_RECORD="$RECORD" MOCK_IGNORE_MAX_FILESIZE=1 \
        sh "$SCRIPT" >"$CASE/stdout" 2>"$CASE/stderr" || RC=$?
    ERR=$(cat "$CASE/stderr")
    assert_rc 1
    assert_err_contains "65536"
    assert_not_executed
}

t_archive_without_agent_entry() {
    new_case noentry
    rm -f -- "$ZIP"
    (cd "$CASE/stage" && zip -q -X -D -r "$ZIP" share)
    ZIP_SHA=$(sha256_of "$ZIP")
    write_sums "$ZIP_SHA  $ASSET"
    run_install
    assert_rc 1
    assert_err_contains "exactly one bin/hermes-agent"
    assert_not_executed
    assert_tmp_clean
}

t_archive_with_duplicate_agent_entries() {
    new_case dupentry
    rm -f -- "$ZIP"
    # The single quotes are deliberate: $FIXTURE_RECORD is fixture text.
    # shellcheck disable=SC2016
    python3 -I -W ignore -c '
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "w") as z:
    z.writestr("bin/hermes-agent", "#!/bin/sh\n: >\"$FIXTURE_RECORD\"\n")
    z.writestr("bin/hermes-agent", "#!/bin/sh\n: >\"$FIXTURE_RECORD\"\n")
' "$ZIP"
    ZIP_SHA=$(sha256_of "$ZIP")
    write_sums "$ZIP_SHA  $ASSET"
    run_install
    assert_rc 1
    assert_err_contains "exactly one bin/hermes-agent"
    assert_not_executed
}

t_local_bundle_success() {
    new_case local
    local_dir="$CASE/my downloads"
    mkdir -p "$local_dir"
    cp -- "$ZIP" "$local_dir/$ASSET"
    prefix="$CASE/local prefix"
    run_install --bundle "$local_dir/$ASSET" --sha256 "$ZIP_SHA" --prefix "$prefix"
    assert_rc 0
    assert_ran_with "$prefix" "$ASSET"
    assert_no_network
    assert_tmp_clean
}

t_local_bundle_uppercase_digest_accepted() {
    new_case localupper
    run_install --bundle "$ZIP" --sha256 "$(printf '%s' "$ZIP_SHA" | tr 'a-f' 'A-F')" \
        --prefix "$CASE/p"
    assert_rc 0
    assert_ran_with "$CASE/p" "$ASSET"
}

t_local_bundle_wrong_digest() {
    new_case localwrong
    wrong=$(printf '%s' "$ZIP_SHA" | tr '0-9a-f' '1-9a-f0')
    run_install --bundle "$ZIP" --sha256 "$wrong" --prefix "$CASE/p"
    assert_rc 1
    assert_err_contains "SHA-256 mismatch"
    assert_not_executed
    assert_no_network
    assert_tmp_clean
}

t_local_bundle_other_target_rejected() {
    new_case localtarget
    other="$CASE/hermes-agent-rs-$VERSION-aarch64-apple-darwin.zip"
    cp -- "$ZIP" "$other"
    run_install --bundle "$other" --sha256 "$ZIP_SHA" --prefix "$CASE/p"
    assert_rc 1
    assert_err_contains "$TARGET"
    assert_not_executed
}

t_local_bundle_short_digest_usage() {
    new_case localshort
    run_install --bundle "$ZIP" --sha256 abc --prefix "$CASE/p"
    assert_rc 2
    assert_err_contains "64 hexadecimal"
    assert_not_executed
}

t_unpaired_bundle_usage() {
    new_case unpaired
    run_install --bundle "$ZIP"
    assert_rc 2
    assert_err_contains "together"
    assert_not_executed
    assert_no_network
}

t_unpaired_sha_usage() {
    new_case unpaired2
    run_install --sha256 "$ZIP_SHA"
    assert_rc 2
    assert_err_contains "together"
    assert_no_network
}

t_relative_prefix_usage() {
    new_case relative
    run_install --prefix "relative dir"
    assert_rc 2
    assert_err_contains "absolute"
    assert_no_network
}

t_unknown_flag_usage() {
    new_case unknown
    run_install --frobnicate
    assert_rc 2
    assert_err_contains "--frobnicate"
    assert_no_network
}

t_help() {
    new_case help
    run_install --help
    assert_rc 0
    assert_out_contains "--prefix"
    assert_out_contains "--bundle"
    assert_no_network
}

# --- run ------------------------------------------------------------------

run_test "sh -n syntax check" t_syntax
run_test "remote install, prefix with spaces, exact argv" t_remote_success_prefix_with_spaces
run_test "remote install, default prefix under HOME with spaces" t_remote_default_prefix_home_with_spaces
run_test "child exit status is preserved" t_child_exit_status_preserved
run_test "missing sum line refuses before archive fetch" t_missing_sum_line
run_test "duplicate sum line refuses" t_duplicate_sum_line
run_test "two versions for one target refuse" t_duplicate_sum_line_other_version
run_test "wrong digest never executes the sentinel" t_wrong_digest_never_executes
run_test "uppercase digest in SHA256SUMS refused" t_uppercase_digest_rejected
run_test "prerelease version refused" t_prerelease_version_rejected
run_test "leading-zero version refused" t_leading_zero_version_rejected
run_test "unsupported arch refused without network" t_unsupported_arch
run_test "unsupported OS refused without network" t_unsupported_os
run_test "root refused" t_root_refused
run_test "asset absent (latest changed) advises rerun" t_asset_absent_latest_changed
run_test "Content-Length mismatch refused" t_content_length_mismatch
run_test "oversized SHA256SUMS caught by post-check" t_oversized_sums_post_check
run_test "archive without bin/hermes-agent refused" t_archive_without_agent_entry
if command -v python3 >/dev/null 2>&1; then
    run_test "archive with duplicate bin/hermes-agent refused" t_archive_with_duplicate_agent_entries
else
    skip_test "archive with duplicate bin/hermes-agent refused" "python3 absent"
fi
run_test "local bundle with spaces installs offline" t_local_bundle_success
run_test "local bundle accepts uppercase --sha256" t_local_bundle_uppercase_digest_accepted
run_test "local bundle wrong digest never executes" t_local_bundle_wrong_digest
run_test "local bundle for another target refused" t_local_bundle_other_target_rejected
run_test "local bundle short digest is a usage error" t_local_bundle_short_digest_usage
run_test "--bundle without --sha256 is a usage error" t_unpaired_bundle_usage
run_test "--sha256 without --bundle is a usage error" t_unpaired_sha_usage
run_test "relative --prefix is a usage error" t_relative_prefix_usage
run_test "unknown flag is a usage error" t_unknown_flag_usage
run_test "--help prints usage" t_help

printf '\n%d passed, %d failed, %d skipped\n' "$PASSED" "$FAILED" "$SKIPPED"
[ "$FAILED" -eq 0 ]
