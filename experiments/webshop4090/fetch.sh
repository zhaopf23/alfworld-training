#!/usr/bin/env bash
set -euo pipefail
rev=f974dc5977908d6007ad178c9f3c48f0c7b39331
dest=${1:?provide a new source directory}
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
curl --fail --location --retry 3 "https://codeload.github.com/langfengQ/verl-agent/tar.gz/$rev" -o "$dest/source.tar.gz"
cd "$dest"
echo '5a359a29a01782ede65be3022e1025de501c80897ef7bcb66df8617404f4e00f  source.tar.gz' | sha256sum -c -
tar -xzf source.tar.gz --strip-components=1
