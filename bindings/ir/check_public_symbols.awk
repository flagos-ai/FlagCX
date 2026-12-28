# Input 1 lists the required names. Input 2 is the final image disassembly.
# Ascend uses a separate namespace for each core. KunlunXin supplies a subset.
BEGIN {
    as1 = (platform == "iluvatar" || platform == "kunlunxin")
    comm = as1 ? "ptr addrspace(1)" : "ptr"
    # The three extern "C" device declarations use the default convention.
    # Derive any target exception from consumer IR, never the cached image.
    expected_cc = "ccc"
    # Function addresses are independent of the comm pointer's address space.
    expected_function_as = 0
    # Clang's NVPTX consumer declares all six i32 arguments without extension.
    # Other SDKs must be checked against their own device compiler first.
    check_i32_extension = (platform == "nvidia")
}

# A void function has no return attributes. Skip linkage/visibility tokens
# and retain the entire remaining prefix so unknown conventions fail closed.
function barrier_cc(    i, cc) {
    for (i = 2; i <= NF && $i != "void"; i++) {
        if ($i ~ /^(external|linkonce|linkonce_odr|weak|weak_odr)$/ ||
            $i ~ /^(dso_local|dso_preemptable|default|hidden|protected|dllexport)$/)
            continue
        cc = cc (cc == "" ? "" : " ") $i
    }
    # llvm-dis normally omits ccc. Numeric IDs may have no separating space.
    return (cc == "" || cc == "cc 0" || cc == "cc0") ? "ccc" : cc
}

# Compare top-level attribute names only. llvm-dis escapes embedded quotes
# as hex. Drop quoted text and nested arguments, leaving %names distinct.
function incompatible_param_attr(tail, n,    attrs, count, i) {
    gsub(/"[^"]*"/, "\"\"", tail)
    while (gsub(/\([^()]*\)/, "", tail)) {}
    count = split(tail, attrs, " ")
    for (i = 1; i <= count; i++) {
        # Register assignments, Swift context and indirect arguments all
        # require caller cooperation absent from the ordinary C declarations.
        if (attrs[i] ~ /^(inreg|nest)$/ ||
            (n > 1 && check_i32_extension && attrs[i] ~ /^(signext|zeroext)$/) ||
            attrs[i] ~ /^(swiftself|swiftasync|swifterror)$/ ||
            attrs[i] ~ /^(byval|sret|inalloca|byref|preallocated)$/)
            return attrs[i]
    }
    return ""
}

# Match the complete type before inspecting attributes. In typed-pointer
# IR, "i32 (i8*, i32)*" is one function pointer, not an integer.
function parameter_error(arg, n,    expected, tail, attr) {
    sub(/^[[:space:]]+/, "", arg)
    if (n == 1) {
        sub(/^i8 addrspace\(1\)\*/, "ptr addrspace(1)", arg)
        sub(/^i8\*/, "ptr", arg)
    }
    expected = n == 1 ? comm : "i32"
    tail = substr(arg, length(expected) + 1)
    if (substr(arg, 1, length(expected)) != expected ||
        (tail != "" && tail !~ /^[[:space:]]+[%"[:alpha:]_]/) ||
        tail ~ /^[[:space:]]+addrspace\(/) {
        if (n == 1 && platform == "kunlunxin")
            return "Missing AS1 descriptor parameter: " name ", expected " expected
        return "expected " expected
    }
    attr = incompatible_param_attr(tail, n)
    if (attr != "")
        return "incompatible attribute " attr
    return ""
}

# llvm-dis prints a function address space just after the optional unnamed
# address marker. Later attributes, section names and body operands can also
# contain addrspace(...) and do not describe the function pointer.
function function_address_space_error(tail,    actual) {
    sub(/^[[:space:]]*/, "", tail)
    sub(/^(local_)?unnamed_addr[[:space:]]+/, "", tail)
    actual = 0
    if (sub(/^addrspace\(/, "", tail)) {
        if (!match(tail, /^[0-9]+\)/))
            return "Malformed function address space"
        actual = substr(tail, 1, RLENGTH - 1) + 0
    }
    if (actual != expected_function_as)
        return "Function address space: expected addrspace(" expected_function_as "), got addrspace(" actual ")"
    return ""
}

# llvm-dis prints the signature on the definition line. Split only top-level
# arguments: both address spaces and attributes such as range(...) use parens.
function barrier_error(line,    args, start, depth, i, ch, error, n, quoted) {
    if (line !~ /[[:space:]]void[[:space:]]+@/)
        return "Expected a void return type"
    args = substr(line, index(line, "@" name "(") + length(name) + 2)
    start = 1
    for (i = 1; i <= length(args); i++) {
        ch = substr(args, i, 1)
        if (ch == "\"")
            quoted = !quoted
        if (quoted)
            continue
        if (ch == "(")
            depth++
        if (depth == 0 && (ch == "," || ch == ")")) {
            error = parameter_error(substr(args, start, i - start), ++n)
            if (error != "")
                return "Parameter " n ": " error
            if (ch == ")") {
                if (n != 7)
                    return "Expected 7 parameters, got " n
                return function_address_space_error(substr(args, i + 1))
            }
            start = i + 1
        }
        if (ch == ")")
            depth--
    }
    return "Unterminated parameter list"
}

FILENAME == ARGV[1] {
    if (NF && $1 !~ /^#/) {
        required[$1 suffix] = 1
        count++
    }
    next
}

# Retired names are absent from the required list, so check them first.
# Only the name being defined counts, never a reference on the right.
function check_retired(symbol, kind) {
    if (symbol ~ /^flagcx((Inter|World)Barrier(Arrive|Wait)S|DevIntraBarrier(Arrive|Wait))(\.(vector|cube))?$/) {
        print $0
        printf "[%s] %s: Retired barrier entry point: %s (%s)\n", platform, image, symbol, kind > "/dev/stderr"
        failed = 1
    }
}

$1 ~ /^@flagcx/ && $2 == "=" {
    # llvm-dis spells out external linkage for data declarations. A definition
    # may still be externally_initialized, which is a separate modifier.
    declaration = 0
    for (i = 3; i <= NF; i++) {
        if ($i == "external" || $i == "extern_weak")
            declaration = 1
        if ($i == "global" || $i == "constant") {
            if (!declaration)
                check_retired(substr($1, 2), $i)
            break
        }
        if ($i == "alias" || $i == "ifunc") {
            check_retired(substr($1, 2), $i)
            break
        }
    }
    next
}

$1 == "define" {
    # Only the first @ names the definition. Calls and arguments may also
    # reference public functions. LLVM prints linkage before visibility.
    name = substr($0, index($0, "@") + 1)
    sub(/\(.*/, "", name)
    check_retired(name, "define")
    if (!(name in required))
        next
    delete required[name]
    if ($2 == "internal" || $2 == "private" || $2 == "available_externally") {
        printf "[%s] %s: Public Device IR symbol not exported: %s (%s)\n", platform, image, name, $2
        failed = 1
        next
    }
    if (name != "flagcxDevBarrierArrive" suffix &&
        name != "flagcxDevBarrierWait" suffix &&
        name != "flagcxDevBarrierSync" suffix)
        next
    reason = barrier_error($0)
    if (reason != "") {
        printf "[%s] %s: Invalid Device IR ABI: %s\n", platform, image, name
        print reason
        printf "Expected: void (%s, i32, i32, i32, i32, i32, i32)\nActual: %s\n", comm, $0
        failed = 1
        next
    }
    actual_cc = barrier_cc()
    if (actual_cc != expected_cc) {
        printf "[%s] %s: Invalid Device IR calling convention: %s (expected %s, got %s)\n", \
            platform, image, name, expected_cc, actual_cc
        print "Actual: " $0
        failed = 1
    }
}

END {
    if (!count) {
        printf "[%s] %s: Empty public Device IR symbol list\n", platform, image
        failed = 1
    }
    for (name in required) {
        printf "[%s] %s: Missing public Device IR symbol: %s\n", platform, image, name
        failed = 1
    }
    if (failed)
        exit 1
}
