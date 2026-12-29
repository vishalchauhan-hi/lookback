#!/bin/zsh
# html figure -> pdf and png preview
C="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"; S="${TMPDIR:-/tmp}"
for f in "$@"; do "$C" --headless=new --disable-gpu --user-data-dir=$S/chrome_$(basename $f .html) --no-pdf-header-footer --print-to-pdf="${f%.html}.pdf" "file://$(realpath $f)" 2>/dev/null; sips -s format png -Z 1800 "${f%.html}.pdf" --out $S/$(basename ${f%.html}).png >/dev/null; done
