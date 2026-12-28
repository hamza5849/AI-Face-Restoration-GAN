# FaceRestore AI

A web app that restores blurry, old or low-quality face photos. Upload a photo,
compare before and after, and download the result.

**Try it: https://hamza5849-face-restore-ai.hf.space**

It uses the pretrained [GFPGAN](https://github.com/TencentARC/GFPGAN) v1.4 model,
a Flask API and a React page.

## Run it on your computer

You need Python 3.11 and Node.js 22 or newer.

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

cd frontend
npm install
npm run build
cd ..

python backend/app.py
```

Open http://127.0.0.1:5000. The first start downloads the AI models (about 550 MB).

To work on the page with live reload, keep the backend running and run
`npm run dev` in `frontend/`, then open http://localhost:5173.

## Run it with Docker

```bash
docker build -t facerestore .
docker run -p 8080:8080 facerestore
```

Open http://localhost:8080. Set the `PORT` variable to use another port.

## The live site

The live site is a [Hugging Face Space](https://huggingface.co/spaces/hamza5849/face-restore-ai)
on a free shared GPU. It uses the same page and restoration code, started by
`space/app.py`. To update it, run `sh space/build.sh` and upload the contents of
`build/space` to the Space.

## API

`POST /restore` with form data:

| Field | Meaning |
|---|---|
| `image` | JPG or PNG, up to 10 MB |
| `strength` | Optional, 0 to 1. Lower values stay closer to the original face. Default 1 |

It returns `{"message", "faces", "image"}`, where `image` is a PNG data URL.
Errors return `{"error"}`. `GET /health` reports whether the server is ready.

## Command line

```bash
python inference_gfpgan.py -i inputs/whole_imgs -o results
```

## Tests

```bash
pip install pytest
python -m pytest
```

## Good to know

- The AI rebuilds missing detail by guessing. The result can look sharp and still
  differ from the real person, so do not use it to identify anyone.
- Only faces are restored. The rest of the photo is just enlarged.
- Photos up to 2048 pixels are doubled in size. Larger ones keep their size, up to
  4096 pixels.
- Photos are processed one at a time, in about 20 to 40 seconds each without a GPU.
- Uploaded photos are processed in memory and never saved.

## Credits

Built on [GFPGAN](https://github.com/TencentARC/GFPGAN) by Tencent ARC, using
[BasicSR](https://github.com/XPixelGroup/BasicSR) and
[facexlib](https://github.com/xinntao/facexlib). See [LICENSE](LICENSE).
