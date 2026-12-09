#!/usr/bin/env bash
# Build the deck, validate it, export PDF and per-slide JPEGs for QA.
set -euo pipefail
cd "$(dirname "$0")"
# PPTX_SKILL (optional): path to the pptx skill folder; when set, the theme colours are written and the deck is validated
export PATH="/Applications/LibreOffice.app/Contents/MacOS:$PATH"
NODE_PATH=$PWD/node_modules node build.js
if [ -n "${PPTX_SKILL:-}" ]; then
  uv run -q --python 3.12 --with python-pptx --with defusedxml --with lxml --with pillow python "$PPTX_SKILL/scripts/office/validate.py" tray_edit_rl.pptx | tail -2
fi
Q=${QA_DIR:-/tmp/tray_qa}; mkdir -p "$Q"; cp tray_edit_rl.pptx "$Q/"
# Korean font: LibreOffice here only sees its own fonts, so NanumGothic.ttc sits in its user font folder
soffice --headless --convert-to pdf --outdir "$Q" "$Q/tray_edit_rl.pptx" >/dev/null 2>&1
cp "$Q/tray_edit_rl.pdf" ./tray_edit_rl.pdf
rm -f "$Q"/slide-*.jpg; pdftoppm -jpeg -r 80 "$Q/tray_edit_rl.pdf" "$Q/slide"
uv run -q --with pillow python - "$Q" <<'PY'
import sys, glob
from PIL import Image
q=sys.argv[1]; fs=sorted(glob.glob(q+'/slide-*.jpg'))
for g in range(0,len(fs),4):
    ims=[Image.open(f) for f in fs[g:g+4]]; w,h=ims[0].size
    sh=Image.new('RGB',(w*2+10,h*2+10),'white')
    for i,im in enumerate(ims): sh.paste(im,((i%2)*(w+10),(i//2)*(h+10)))
    sh.save(f'{q}/sheet{g//4+1}.jpg',quality=85)
print(len(fs),'slides')
PY
