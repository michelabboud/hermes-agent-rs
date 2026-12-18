#!/bin/sh
# Hermes Agent RS — Unix bootstrap installer.
#
# Downloads the latest native release bundle for this machine from
# GitHub (or takes a local bundle), verifies its SHA-256 before anything
# is extracted or run, then hands it to the bundle's own
# `hermes-agent install`, which stages and selects it under the prefix.
#
# Trust chain: SHA256SUMS and the archive come from the same
# `releases/latest/download` route over HTTPS (HTTPS-only redirects);
# the archive's digest must equal its single SHA256SUMS line before the
# one entry `bin/hermes-agent` is streamed out of it. Nothing else in
# the archive is extracted by this script.
#
# This script never edits shell startup files, never registers a
# service, refuses to run as root, and needs only POSIX sh, curl,
# unzip and sha256sum (Linux) or shasum (macOS).
#
# Usage: sh install.sh [--prefix PATH] [--bundle PATH --sha256 HEX]
set -eu
umask 077

# --- constants --------------------------------------------------------------

RELEASE_BASE_URL='https://github.com/michelabboud/hermes-agent-rs/releases/latest/download'
SUMS_NAME='SHA256SUMS'
ASSET_PREFIX='hermes-agent-rs-'
# Entry streamed out of the verified archive.
AGENT_ENTRY='bin/hermes-agent'
# Default prefix, below $HOME (same as `hermes-agent install`).
DEFAULT_PREFIX_TAIL='.local/share/hermes-agent-rs'
# SHA256SUMS is a handful of lines; 64 KiB is generous.
SUMS_MAX_BYTES=65536
# Same cap the Rust installer applies to a bundle (512 MiB).
ARCHIVE_MAX_BYTES=536870912
# The extracted agent executable must be 1 byte .. 256 MiB.
AGENT_MAX_BYTES=268435456
CONNECT_TIMEOUT_SECS=10
SUMS_MAX_TIME_SECS=180
# The archive is far larger than SHA256SUMS; a slow link still finishes,
# and a stalled transfer is cut by the speed floor below.
ARCHIVE_MAX_TIME_SECS=1800
STALL_FLOOR_BYTES_PER_SEC=1024
STALL_WINDOW_SECS=60
MAX_REDIRECTS=10
# Version components longer than this are refused (always fits in u64).
MAX_VERSION_PART_DIGITS=19

EXIT_FAILURE=1
EXIT_USAGE=2

PROG='install.sh'
WORK_DIR=''

# --- output -----------------------------------------------------------------

say() {
    printf '%s\n' "$*"
}

err() {
    printf '%s: error: %s\n' "$PROG" "$*" >&2
}

die() {
    err "$@"
    exit "$EXIT_FAILURE"
}

usage_error() {
    err "$@"
    printf "Run '%s --help' for usage.\n" "$PROG" >&2
    exit "$EXIT_USAGE"
}

usage() {
    cat <<EOF
Install Hermes Agent RS for the current user.

Usage:
  sh install.sh [--prefix PATH]
  sh install.sh --bundle PATH --sha256 HEX [--prefix PATH]

Options:
  --prefix PATH   Absolute install prefix
                  (default: \$HOME/$DEFAULT_PREFIX_TAIL)
  --bundle PATH   Install this local release ZIP instead of downloading
                  the latest release (requires --sha256)
  --sha256 HEX    Expected SHA-256 of --bundle (64 hexadecimal characters;
                  requires --bundle)
  --help          Show this help

Supported platforms: Linux x86_64, macOS arm64, macOS x86_64.
Requires: curl, unzip, and sha256sum (Linux) or shasum (macOS).
Nothing outside the prefix is changed: no shell startup files, no
services, no root.
EOF
}

# --- small checks -------------------------------------------------------------

# True iff $1 is 64 lowercase hexadecimal characters.
is_lower_sha256() {
    case $1 in
        *[!0-9a-f]*) return 1 ;;
    esac
    [ "${#1}" -eq 64 ]
}

# True iff $1 is one decimal version component: digits only, no
# leading zero except a lone 0, at most MAX_VERSION_PART_DIGITS long.
is_version_part() {
    case $1 in
        '' | *[!0-9]*) return 1 ;;
        0) return 0 ;;
        0*) return 1 ;;
    esac
    [ "${#1}" -le "$MAX_VERSION_PART_DIGITS" ]
}

# True iff $1 is a stable MAJOR.MINOR.PATCH version (no prerelease or
# build suffix), matching the Rust installer's rule.
is_stable_version() {
    v=$1
    case $v in
        *.*.*.*) return 1 ;;
        *.*.*) ;;
        *) return 1 ;;
    esac
    major=${v%%.*}
    rest=${v#*.}
    minor=${rest%%.*}
    patch=${rest#*.}
    is_version_part "$major" && is_version_part "$minor" && is_version_part "$patch"
}

# Byte size of file $1, digits only.
file_size() {
    wc -c <"$1" | tr -d ' \t\n'
}

# Lowercase SHA-256 of file $1. Hashed from stdin so the tool never
# escapes an unusual file name in its output.
file_sha256() {
    case $HOST_OS in
        Linux) sum_line=$(sha256sum <"$1") ;;
        Darwin) sum_line=$(shasum -a 256 <"$1") ;;
        *) die "no SHA-256 tool for $HOST_OS" ;;
    esac
    printf '%s\n' "${sum_line%% *}"
}

require_tool() {
    command -v "$1" >/dev/null 2>&1 || die "'$1' is required but was not found on PATH"
}

# --- platform -----------------------------------------------------------------

detect_target() {
    HOST_OS=$(uname -s)
    host_arch=$(uname -m)
    case "$HOST_OS $host_arch" in
        'Linux x86_64') TARGET='x86_64-unknown-linux-gnu' ;;
        'Darwin arm64') TARGET='aarch64-apple-darwin' ;;
        'Darwin x86_64') TARGET='x86_64-apple-darwin' ;;
        *)
            die "unsupported platform '$HOST_OS $host_arch'; supported:" \
                "Linux x86_64 (x86_64-unknown-linux-gnu)," \
                "macOS arm64 (aarch64-apple-darwin)," \
                "macOS x86_64 (x86_64-apple-darwin)"
            ;;
    esac
}

# --- temp directory -------------------------------------------------------------

cleanup() {
    if [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
        rm -rf -- "$WORK_DIR"
    fi
}

make_work_dir() {
    temp_root=${TMPDIR:-/tmp}
    temp_root=${temp_root%/}
    [ -n "$temp_root" ] || temp_root=/tmp
    [ -d "$temp_root" ] || die "temporary directory '$temp_root' does not exist"
    # Assigned only on success, so cleanup never sees a partial value.
    created=$(mktemp -d "$temp_root/hermes-agent-rs-install.XXXXXXXXXX") ||
        die "could not create a private temporary directory under '$temp_root'"
    [ -d "$created" ] || die "mktemp did not create a directory"
    WORK_DIR=$created
    chmod 0700 "$WORK_DIR"
}

# --- download -------------------------------------------------------------------

# fetch URL DEST MAX_BYTES MAX_TIME_SECS
# Downloads over HTTPS only (redirects included), with timeouts and a
# size cap, then checks the byte count against the cap and against the
# final response's Content-Length when one was sent. Returns curl's
# status on transfer failure (22 = HTTP error, e.g. 404) and 90 when a
# size check fails, so callers can phrase the advice.
FETCH_SIZE_FAILURE=90
fetch() {
    url=$1
    dest=$2
    max_bytes=$3
    max_time=$4
    headers="$dest.headers"
    curl_status=0
    curl --fail --silent --show-error --location \
        --proto '=https' --proto-redir '=https' --max-redirs "$MAX_REDIRECTS" \
        --connect-timeout "$CONNECT_TIMEOUT_SECS" --max-time "$max_time" \
        --speed-limit "$STALL_FLOOR_BYTES_PER_SEC" --speed-time "$STALL_WINDOW_SECS" \
        --max-filesize "$max_bytes" \
        --dump-header "$headers" --output "$dest" \
        "$url" || curl_status=$?
    if [ "$curl_status" -ne 0 ]; then
        case $curl_status in
            63) err "$url is larger than the $max_bytes-byte limit" ;;
            *) err "download of $url failed (curl exit $curl_status)" ;;
        esac
        return "$curl_status"
    fi
    [ -f "$dest" ] || {
        err "download of $url produced no file"
        return "$FETCH_SIZE_FAILURE"
    }
    actual=$(file_size "$dest")
    if [ "$actual" -gt "$max_bytes" ]; then
        err "$url is $actual bytes, over the $max_bytes-byte limit"
        return "$FETCH_SIZE_FAILURE"
    fi
    # Content-Length of the final response (a redirect chain dumps one
    # header block per hop; each status line resets the value).
    expected=$(awk '
        { sub(/\r$/, "") }
        /^HTTP\// { cl = "" }
        tolower($1) == "content-length:" { cl = $2 }
        END { print cl }
    ' "$headers")
    if [ -n "$expected" ]; then
        case $expected in
            *[!0-9]*)
                err "$url sent an invalid Content-Length '$expected'"
                return "$FETCH_SIZE_FAILURE"
                ;;
        esac
        if [ "$actual" -ne "$expected" ]; then
            err "$url: received $actual bytes but Content-Length was $expected"
            return "$FETCH_SIZE_FAILURE"
        fi
    fi
    return 0
}

RERUN_ADVICE='The latest release may have changed during the download; rerun the installer. Nothing was installed.'

# Sets ASSET_NAME and EXPECTED_SHA from the single SHA256SUMS line for
# this target.
select_sum_line() {
    sums=$1
    matches=0
    match_line=''
    while IFS= read -r line || [ -n "$line" ]; do
        name=${line#*  }
        [ "$name" != "$line" ] || continue
        case $name in
            "$ASSET_PREFIX"*"-$TARGET.zip")
                matches=$((matches + 1))
                match_line=$line
                ;;
        esac
    done <"$sums"
    if [ "$matches" -eq 0 ]; then
        die "no SHA256SUMS line names a $TARGET archive in the latest release." \
            "The release may still be uploading or may not support this platform; rerun later."
    fi
    if [ "$matches" -ne 1 ]; then
        die "$matches SHA256SUMS lines name a $TARGET archive; expected exactly one." \
            "Refusing to guess. $RERUN_ADVICE"
    fi
    EXPECTED_SHA=${match_line%%  *}
    ASSET_NAME=${match_line#*  }
    version=${ASSET_NAME#"$ASSET_PREFIX"}
    version=${version%"-$TARGET.zip"}
    is_stable_version "$version" ||
        die "SHA256SUMS names version '$version', which is not a stable MAJOR.MINOR.PATCH release"
    is_lower_sha256 "$EXPECTED_SHA" ||
        die "the SHA256SUMS digest for $ASSET_NAME is not 64 lowercase hexadecimal characters"
}

fetch_latest() {
    sums="$WORK_DIR/$SUMS_NAME"
    fetch "$RELEASE_BASE_URL/$SUMS_NAME" "$sums" "$SUMS_MAX_BYTES" "$SUMS_MAX_TIME_SECS" ||
        die "could not download $SUMS_NAME for the latest release"
    select_sum_line "$sums"
    say "Downloading $ASSET_NAME"
    ARCHIVE="$WORK_DIR/$ASSET_NAME"
    fetch "$RELEASE_BASE_URL/$ASSET_NAME" "$ARCHIVE" "$ARCHIVE_MAX_BYTES" "$ARCHIVE_MAX_TIME_SECS" ||
        die "could not download $ASSET_NAME. $RERUN_ADVICE"
}

# --- local bundle ---------------------------------------------------------------

stage_local_bundle() {
    [ -f "$BUNDLE" ] || die "--bundle '$BUNDLE' is not a regular file"
    [ -r "$BUNDLE" ] || die "--bundle '$BUNDLE' is not readable"
    base=${BUNDLE##*/}
    case $base in
        "$ASSET_PREFIX"*.zip)
            case $base in
                *"-$TARGET.zip") ;;
                *) die "--bundle '$base' is not a $TARGET bundle" ;;
            esac
            version=${base#"$ASSET_PREFIX"}
            version=${version%"-$TARGET.zip"}
            is_stable_version "$version" ||
                die "--bundle names version '$version', which is not a stable MAJOR.MINOR.PATCH release"
            ;;
        *.zip | *.ZIP) ;;
        *) base="$ASSET_PREFIX$TARGET-bundle.zip" ;;
    esac
    size=$(file_size "$BUNDLE")
    [ "$size" -le "$ARCHIVE_MAX_BYTES" ] ||
        die "--bundle is $size bytes, over the $ARCHIVE_MAX_BYTES-byte limit"
    # Verify and install a private copy so the file cannot change
    # between the digest check, the extraction and the install.
    ARCHIVE="$WORK_DIR/$base"
    cp -- "$BUNDLE" "$ARCHIVE" || die "could not copy --bundle into '$WORK_DIR'"
    size=$(file_size "$ARCHIVE")
    [ "$size" -le "$ARCHIVE_MAX_BYTES" ] ||
        die "--bundle grew past the $ARCHIVE_MAX_BYTES-byte limit while being copied"
    ASSET_NAME=$base
}

# --- verify, extract, run -------------------------------------------------------

verify_archive() {
    [ -s "$ARCHIVE" ] || die "$ASSET_NAME is empty"
    actual_sha=$(file_sha256 "$ARCHIVE")
    if [ "$actual_sha" != "$EXPECTED_SHA" ]; then
        if [ "$MODE" = remote ]; then
            die "SHA-256 mismatch for $ASSET_NAME (expected $EXPECTED_SHA, got $actual_sha). $RERUN_ADVICE"
        fi
        die "SHA-256 mismatch for --bundle (expected $EXPECTED_SHA, got $actual_sha). Nothing was installed."
    fi
}

extract_agent() {
    listing="$WORK_DIR/entries.txt"
    unzip -Z1 "$ARCHIVE" >"$listing" 2>/dev/null ||
        die "could not list the entries of $ASSET_NAME"
    count=$(grep -c -F -x -- "$AGENT_ENTRY" "$listing" || true)
    [ "$count" = 1 ] ||
        die "$ASSET_NAME must contain exactly one $AGENT_ENTRY entry (found ${count:-0})"
    AGENT="$WORK_DIR/hermes-agent"
    unzip -p "$ARCHIVE" "$AGENT_ENTRY" >"$AGENT" ||
        die "could not extract $AGENT_ENTRY from $ASSET_NAME"
    size=$(file_size "$AGENT")
    [ "$size" -gt 0 ] || die "$AGENT_ENTRY in $ASSET_NAME is empty"
    [ "$size" -le "$AGENT_MAX_BYTES" ] ||
        die "$AGENT_ENTRY in $ASSET_NAME is $size bytes, over the $AGENT_MAX_BYTES-byte limit"
    chmod 0700 "$AGENT"
}

run_agent_install() {
    status=0
    "$AGENT" install --bundle "$ARCHIVE" --sha256 "$EXPECTED_SHA" --prefix "$PREFIX" || status=$?
    if [ "$status" -ne 0 ]; then
        err "hermes-agent install failed (exit $status)"
        if [ "$status" -eq 126 ]; then
            err "the temporary directory may be mounted noexec; set TMPDIR to a directory you own that allows execution and rerun"
        fi
        exit "$status"
    fi
}

# --- arguments ------------------------------------------------------------------

PREFIX=''
BUNDLE=''
SHA_ARG=''
prefix_set=false
bundle_set=false
sha_set=false

need_value() {
    [ "$2" -ge 2 ] || usage_error "$1 needs a value"
}

while [ $# -gt 0 ]; do
    case $1 in
        --help | -h)
            usage
            exit 0
            ;;
        --prefix)
            need_value "$1" "$#"
            [ "$prefix_set" = false ] || usage_error "--prefix given twice"
            PREFIX=$2
            prefix_set=true
            shift 2
            ;;
        --prefix=*)
            [ "$prefix_set" = false ] || usage_error "--prefix given twice"
            PREFIX=${1#--prefix=}
            prefix_set=true
            shift
            ;;
        --bundle)
            need_value "$1" "$#"
            [ "$bundle_set" = false ] || usage_error "--bundle given twice"
            BUNDLE=$2
            bundle_set=true
            shift 2
            ;;
        --bundle=*)
            [ "$bundle_set" = false ] || usage_error "--bundle given twice"
            BUNDLE=${1#--bundle=}
            bundle_set=true
            shift
            ;;
        --sha256)
            need_value "$1" "$#"
            [ "$sha_set" = false ] || usage_error "--sha256 given twice"
            SHA_ARG=$2
            sha_set=true
            shift 2
            ;;
        --sha256=*)
            [ "$sha_set" = false ] || usage_error "--sha256 given twice"
            SHA_ARG=${1#--sha256=}
            sha_set=true
            shift
            ;;
        *)
            usage_error "unknown argument '$1'"
            ;;
    esac
done

if [ "$bundle_set" != "$sha_set" ]; then
    usage_error "--bundle and --sha256 must be given together"
fi

if [ "$bundle_set" = true ]; then
    MODE=local
    [ -n "$BUNDLE" ] || usage_error "--bundle needs a non-empty path"
    EXPECTED_SHA=$(printf '%s' "$SHA_ARG" | tr 'A-F' 'a-f')
    is_lower_sha256 "$EXPECTED_SHA" ||
        usage_error "--sha256 must be 64 hexadecimal characters"
else
    MODE=remote
    EXPECTED_SHA=''
fi

if [ "$prefix_set" = true ]; then
    case $PREFIX in
        /*) ;;
        *) usage_error "--prefix '$PREFIX' must be an absolute path" ;;
    esac
else
    case ${HOME:-} in
        /*) PREFIX="${HOME%/}/$DEFAULT_PREFIX_TAIL" ;;
        *) usage_error "HOME is not an absolute path; pass --prefix to choose the install location" ;;
    esac
fi
PREFIX_BIN="${PREFIX%/}/bin"

# --- main -----------------------------------------------------------------------

if [ "$(id -u)" -eq 0 ]; then
    die "refusing to run as root; run as the user who will use Hermes Agent (it installs under that user's home)"
fi

detect_target
require_tool unzip
case $HOST_OS in
    Linux) require_tool sha256sum ;;
    Darwin) require_tool shasum ;;
esac
if [ "$MODE" = remote ]; then
    require_tool curl
fi

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
make_work_dir

if [ "$MODE" = remote ]; then
    fetch_latest
else
    stage_local_bundle
fi
verify_archive
extract_agent
run_agent_install

say ''
say 'Hermes Agent RS is installed.'
say "Add this directory to your PATH: $PREFIX_BIN"
say "  for example, in your shell profile: export PATH=\"$PREFIX_BIN:\$PATH\""
say 'Then run: hermes-agent setup'
say 'Optional, after setup, to keep the gateway running as a user service: hermes-agent gateway install'
