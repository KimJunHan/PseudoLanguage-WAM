#!/usr/bin/env bash
# export_release.sh 결과를 새 git 저장소로 만들어 GitHub 에 올린다.  사전: gh auth login
#   GH_REPO=<계정>/<저장소> bash release/push_github.sh [OUT=~/sv_release] [--public]
set -euo pipefail
OUT="${1:-$HOME/sv_release}"; : "${GH_REPO:?GH_REPO 를 지정하세요}"; VIS="--private"; [[ "${2:-}" == "--public" ]] && VIS="--public"
cd "$OUT/github"; git init -q -b main; git add -A; git commit -qm "Initial release: Kookmin campus AD testbed (2026-11-30)"
gh repo create "$GH_REPO" $VIS --source . --push
