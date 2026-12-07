#!/bin/sh
# Accept the CatGT binary path followed by individual CatGT argument strings.
binary=$1
shift

if [ -x "$binary" ]; then
    exec "$binary" "$@"
fi

# The lab's Linux distribution has a readable ELF binary without execute permission.
exec /lib64/ld-linux-x86-64.so.2 "$binary" "$@"
