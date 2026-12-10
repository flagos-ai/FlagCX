#!/bin/sh
# Native/IR build state uses only the shell and the existing host utilities.
# Configuration records are data, never sourced or evaluated.
set -eu
LC_ALL=C
export LC_ALL

fail() { printf 'Device IR build state: %s\n' "$*" >&2; exit 1; }
hex() { od -An -v -tx1 | tr -d ' \n'; }
record() {
    printf '%s %s ' "$1" "$2"
    printf '%s' "$3" | hex
    printf '\n'
}
physical_dir() {
    if [ -d "$1" ]; then
        (CDPATH= cd -P "$1" && pwd -P)
    else
        case "$1" in /*|'') printf '%s\n' "$1";; *) printf '%s/%s\n' "$PWD" "$1";; esac
    fi
}
absolute_file() {
    af_dir=$(dirname "$1")
    printf '%s/%s\n' "$(physical_dir "$af_dir")" "$(basename "$1")"
}
tool_info() {
    # Intentional word splitting for command variables such as "ccache clang".
    # Disable glob expansion and never eval command text.
    ti_command=$1
    set -f
    set -- $ti_command
    [ "$#" -gt 0 ] || return 0
    ti_path=$(command -v "$1" 2>/dev/null || :)
    printf 'command=%s\npath=%s\n' "$ti_command" "$ti_path"
    if [ -f "$ti_path" ]; then
        ls -Lln "$ti_path"
        cksum < "$ti_path"
        "$@" --version 2>&1 || :
    fi
}
configuration() {
    record schema version 2
    cfg_last_command=
    cfg_last_info=
    while [ "$#" -gt 0 ]; do
        [ "$#" -ge 2 ] || fail "missing configuration value"
        cfg_option=$1 cfg_entry=$2
        shift 2
        case "$cfg_entry" in *=*) ;; *) fail "expected name=value";; esac
        cfg_key=${cfg_entry%%=*}
        cfg_value=${cfg_entry#*=}
        case "$cfg_option" in
            --field) record field "$cfg_key" "$cfg_value";;
            --tool)
                if [ "$cfg_value" != "$cfg_last_command" ]; then
                    cfg_last_info=$(tool_info "$cfg_value") || return 1
                    cfg_last_command=$cfg_value
                fi
                record tool "$cfg_key" "$cfg_last_info"
                ;;
            --sdk)
                cfg_root=$(physical_dir "$cfg_value") || return 1
                record sdk "$cfg_key" "$cfg_root"
                if [ -n "$cfg_value" ]; then
                    for cfg_version in VERSION version.txt version.info version.json; do
                        if [ -f "$cfg_value/$cfg_version" ]; then
                            cfg_contents=$(cat "$cfg_value/$cfg_version") || return 1
                            record sdk_version "$cfg_key/$cfg_version" "$cfg_contents"
                        fi
                    done
                fi
                ;;
            *) fail "unknown configuration option: $cfg_option";;
        esac
    done
    record environment PATH "${PATH-}"
    record environment CPATH "${CPATH-}"
    record environment CPLUS_INCLUDE_PATH "${CPLUS_INCLUDE_PATH-}"
    record environment LIBRARY_PATH "${LIBRARY_PATH-}"
}
signature() {
    # Capture first so failed probes cannot be hidden by a pipeline. Encoding
    # the full record stream avoids checksum collisions in configuration keys.
    sig_records=$(configuration "$@") || return 1
    printf '%s' "$sig_records" | hex
    printf '\n'
}
matches() {
    [ -f "$state" ] && printf '%s\n' "$expected" | cmp -s - "$state"
}
start_temporary() {
    mkdir -p "$1"
    temporary=$(mktemp -d "$(physical_dir "$1")/.device-ir.XXXXXXXX") || exit 1
    trap 'rm -rf "$temporary"' 0
    trap 'exit 1' 1 2 3 15
}
configure() {
    [ "$1" = --state ] && state=$2 && shift 2
    [ "$1" = --expected ] && expected=$2 && shift 2
    actual=$(signature "$@") || exit 1
    [ "$actual" = "$expected" ] || fail "toolchain changed during configuration; retry the build"
    if ! matches; then
        start_temporary "$(dirname "$state")"
        printf '%s\n' "$actual" > "$temporary/config"
        mv -f "$temporary/config" "$state"
    fi
}
rewrite_run() {
    # Rotate the original argument vector once, appending rewritten words.
    # Preserve argument boundaries without arrays or eval.
    rr_count=$#
    depfile=
    rr_output_seen=0
    while [ "$rr_count" -gt 0 ]; do
        rr_word=$1
        shift
        rr_count=$((rr_count - 1))
        case "$rr_word" in
            -o)
                [ "$rr_count" -gt 0 ] || fail "missing -o argument"
                [ "$1" = "$output" ] || fail "-o does not match the declared output"
                shift
                rr_count=$((rr_count - 1))
                rr_output_seen=1
                set -- "$@" -o "$temporary/$(basename "$output")"
                ;;
            -MF)
                [ "$rr_count" -gt 0 ] || fail "missing -MF argument"
                depfile=$(absolute_file "$1")
                shift
                rr_count=$((rr_count - 1))
                set -- "$@" -MF "$temporary/dependencies.d"
                ;;
            *) set -- "$@" "$rr_word";;
        esac
    done
    if [ "$mode" = run ]; then
        [ "$rr_output_seen" = 1 ] || fail "missing declared output"
        "$@"
    else
        (CDPATH= cd "$temporary" && "$@")
    fi
}
run_output() {
    output= stage= raw_name=
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --output) output=$2; shift 2;;
            --stage) stage=$2; shift 2;;
            --raw-name) raw_name=$2; shift 2;;
            --) shift; break;;
            *) fail "unknown compile option: $1";;
        esac
    done
    [ -n "$output" ] || fail "missing output"
    start_temporary "$(dirname "$output")"
    rewrite_run "$@"
    case "$mode" in
        run)
            [ -f "$temporary/$(basename "$output")" ] || fail "command produced no output"
            mv -f "$temporary/$(basename "$output")" "$output"
            ;;
        musa)
            [ -f "$temporary/$raw_name" ] || fail "mcc produced no $raw_name"
            mv -f "$temporary/$raw_name" "$output"
            ;;
        ascend)
            set -- "$temporary/"*-vec.bc
            [ "$#" = 1 ] && [ -f "$1" ] || fail "expected one Ascend vec module"
            vector_module=$1
            set -- "$temporary/"*-cube.bc
            [ "$#" = 1 ] && [ -f "$1" ] || fail "expected one Ascend cube module"
            cube_module=$1
            mkdir -p "$stage"
            mv -f "$vector_module" "$stage/device-vec.bc"
            mv -f "$cube_module" "$stage/device-cube.bc"
            printf 'complete\n' > "$temporary/stamp"
            mv -f "$temporary/stamp" "$output"
            ;;
    esac
    if [ -n "$depfile" ] && [ -f "$temporary/dependencies.d" ]; then
        mkdir -p "$(dirname "$depfile")"
        mv -f "$temporary/dependencies.d" "$depfile"
    fi
}
publish_options() {
    state= expected= manifest= build= headers= native=
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --state) state=$2;;
            --expected) expected=$2;;
            --manifest) manifest=$2;;
            --build-dir) build=$(physical_dir "$2");;
            --headers) headers=$2;;
            --native-config) native=$2;;
            --artifact) ;;
            *) fail "unknown publish option: $1";;
        esac
        shift 2
    done
}
file_record() {
    fr_path=$(absolute_file "$1")
    case "$fr_path" in "$build/"*) fr_name=${fr_path#"$build/"};; *) fail "artifact outside build directory";; esac
    fr_sum=$(cksum < "$fr_path") || return 1
    set -- $fr_sum
    printf 'file %s %s %s\n' "$1" "$2" "$fr_name"
}
publish_records() {
    printf 'flagcx-device-ir-build-v2\nconfig %s\n' "$expected"
    if [ -n "$native" ]; then
        pr_sum=$(cksum < "$native") || return 1
        set -- $pr_sum "$@"
        printf 'native %s %s\n' "$1" "$2"
        shift 2
    else
        printf 'native - -\n'
    fi
    while [ "$#" -gt 0 ]; do
        if [ "$1" = --artifact ]; then
            file_record "$2" || return 1
        fi
        shift 2
    done
    [ -s "$headers" ] || fail "empty header manifest"
    while IFS= read -r pr_header; do
        [ -n "$pr_header" ] || fail "empty header name"
        file_record "$build/include/$pr_header" || return 1
    done < "$headers"
}
publish() {
    publish_options "$@"
    matches || fail "Device IR configuration changed during the build"
    start_temporary "$(dirname "$manifest")"
    publish_records "$@" > "$temporary/manifest"
    mv -f "$temporary/manifest" "$manifest"
}

[ "$#" -gt 0 ] || fail "missing action"
mode=$1
shift
case "$mode" in
    signature) signature "$@";;
    configure) configure "$@";;
    matches)
        [ "$1" = --state ] && state=$2 && shift 2
        [ "$1" = --expected ] && expected=$2
        matches
        ;;
    invalidate)
        [ "$1" = --manifest ] || fail "missing manifest"
        rm -f "$2" "$2.json"
        ;;
    run|musa|ascend) run_output "$@";;
    publish) publish "$@";;
    *) fail "unknown action: $mode";;
esac
