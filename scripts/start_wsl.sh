#!/usr/bin/env bash
# Former name of start.sh, kept so existing shortcuts keep working.
exec bash "$(dirname "${BASH_SOURCE[0]}")/start.sh" "$@"
