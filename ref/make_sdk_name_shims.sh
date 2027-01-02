#!/bin/sh
# Generate SDK-name forwarding headers for the renamed ref/stub headers.
#
# Border.h is shared between the real SDK build and the stub-only compiles,
# so it keeps the SDK include names "Param_Utils.h" / "String_Utils.h".
# The local stubs use responsibility names (Param_Recording.h /
# String_Macros.h) instead, so stub compiles add .tmp/sdk_names/ to the
# include path; these generated headers forward to the real stub files.
#
# Output is untracked (.tmp/ is gitignored) and regenerated on every use.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out="$root/.tmp/sdk_names"
mkdir -p "$out"

printf '#include "%s/ref/stub/Param_Recording.h"\n' "$root" > "$out/Param_Utils.h"
printf '#include "%s/ref/stub/String_Macros.h"\n' "$root" > "$out/String_Utils.h"
