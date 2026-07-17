#!/usr/bin/env bash
# Recompile the paper (pdflatex + bibtex) using a texlive Docker image.
set -euo pipefail
cd "$(dirname "$0")"

IMAGE=nonet-texlive

# Build a derived image once: latest-small lacks a few packages the paper needs.
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker build -t "$IMAGE" - <<'EOF'
FROM texlive/texlive:latest-small
RUN tlmgr install fontawesome5 || tlmgr update --self && tlmgr install fontawesome5
EOF
fi

tex() {
    docker run --rm -v "$PWD":/work -w /work -u "$(id -u):$(id -g)" \
        "$IMAGE" "$@"
}

# Bibliography is embedded in main.tex (thebibliography), so no bibtex step;
# two passes resolve cross-references and citations.
tex pdflatex -interaction=nonstopmode main.tex
tex pdflatex -interaction=nonstopmode main.tex

echo "Done: $PWD/main.pdf"
