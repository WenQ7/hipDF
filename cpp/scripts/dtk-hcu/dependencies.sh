# SPDX-License-Identifier: Apache-2.0
# Sourced by build-hcu.sh. Only touch private, versioned dependency trees.
fetch() {
  local file=$1 url=$2 sha=$3
  if [[ ! -f $file ]]; then
    echo "Downloading ${file##*/}"
    curl -fsSL --connect-timeout 20 --retry 3 -o "$tmp/archive" "$url"
    echo "$sha  $tmp/archive" | sha256sum --check --status || fail "Checksum mismatch: $url"
    mv "$tmp/archive" "$file"
  fi
  echo "$sha  $file" | sha256sum --check --status || fail "Checksum mismatch: $file"
}

# Use Git credentials for private repositories without putting tokens in URLs.
fetch_git() {
  local dest=$1 repo=$2 rev=$3
  local mirror="$cache/${repo##*/}-$rev.git"
  if [[ ! -d $mirror ]]; then git init --bare -q "$mirror"; fi
  if ! git --git-dir="$mirror" cat-file -e "$rev^{commit}" 2>/dev/null; then
    echo "Fetching $repo at $rev"
    GIT_TERMINAL_PROMPT=0 git --git-dir="$mirror" fetch --no-tags --depth=1 \
      "https://github.com/$repo.git" "$rev:refs/heads/pinned" ||
      fail "Cannot fetch $repo. Configure Git read access or set HIPCOLLECTIONS_SOURCE to a local checkout."
  fi
  [[ $(git --git-dir="$mirror" rev-parse --verify "$rev^{commit}") == "$rev" ]] ||
    fail "Unexpected revision for $repo"
  mkdir "$dest"
  git --git-dir="$mirror" archive "$rev" | tar -xf - -C "$dest"
}

cache=$(realpath -m "${HIPDF_CACHE:-$home/cache}")
mkdir -p "$cache"
tmp=$(mktemp -d "$home/.deps.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
manifest=$src/cpp/scripts/dtk-hcu/dependencies.txt
patch_file=$src/cpp/cmake/thirdparty/patches/hipmm_optional_managed_pool.diff
stamp=$(cat "$manifest" "$patch_file" "${BASH_SOURCE[0]}" | sha256sum | cut -c1-16)
if [[ -n ${HIPCOLLECTIONS_SOURCE:-} ]]; then
  [[ -f $HIPCOLLECTIONS_SOURCE/include/cuco/static_map.cuh ]] ||
    fail "Invalid HIPCOLLECTIONS_SOURCE: $HIPCOLLECTIONS_SOURCE"
  # Keep overrides separate so a later default build still fetches the pinned tree.
  stamp="$stamp-local-cuco"
fi
dep="$home/deps-$stamp"
if [[ ! -f $dep/.ready ]]; then
  mkdir "$tmp/deps"
  fetch "$cache/CPM_0.40.2.cmake" https://github.com/cpm-cmake/CPM.cmake/releases/download/v0.40.2/CPM.cmake \
    c8cdc32c03816538ce22781ed72964dc864b2a34a310d3b7104812a5ca2d835d
  cp "$cache/CPM_0.40.2.cmake" "$tmp/deps/"
  while read -r name repo rev sha; do
    [[ -n $name && $name != \#* ]] || continue
    if [[ $name == collections && -n ${HIPCOLLECTIONS_SOURCE:-} ]]; then continue; fi
    if [[ $sha == git ]]; then
      fetch_git "$tmp/deps/$name" "$repo" "$rev"
      continue
    fi
    archive="$cache/$name-$rev.tar.gz"
    fetch "$archive" "https://codeload.github.com/$repo/tar.gz/$rev" "$sha"
    mkdir "$tmp/deps/$name"
    tar -xzf "$archive" --strip-components=1 -C "$tmp/deps/$name"
  done < "$manifest"

  # The DTK HIP headers do not expose the managed-pool API.
  patch --batch -p1 -d "$tmp/deps/hipmm" < "$patch_file"
  # The library-only path in these two pinned projects works with CMake 3.29.
  # Keep their original policy settings on newer CMake.
  for file in "$tmp/deps/hipmm/cpp/CMakeLists.txt" "$tmp/deps/logger/CMakeLists.txt"; do
    sed -i 's/^cmake_minimum_required(VERSION 3\.30\.4 FATAL_ERROR)/cmake_minimum_required(VERSION 3.29...3.30.4 FATAL_ERROR)/' "$file"
    grep -Fq 'cmake_minimum_required(VERSION 3.29...3.30.4 FATAL_ERROR)' "$file"
  done
  touch "$tmp/deps/.ready"
  mv -T "$tmp/deps" "$dep"
fi
rm -rf -- "$tmp"
trap - EXIT
