#!/bin/sh
# Collect everything the Hugging Face Space needs into build/space.
set -e
cd "$(dirname "$0")/.."

out=build/space
rm -rf "$out"
mkdir -p "$out/backend" "$out/gfpgan/archs" "$out/frontend"

(cd frontend && VITE_BACKEND=gradio npx vite build --assetsDir page --outDir "../$out/frontend/dist")

cp space/app.py space/README.md space/requirements.txt LICENSE "$out/"
cp backend/restoration.py "$out/backend/"
cp gfpgan/*.py "$out/gfpgan/"
cp gfpgan/archs/*.py "$out/gfpgan/archs/"
echo "Ready to upload: $out"
