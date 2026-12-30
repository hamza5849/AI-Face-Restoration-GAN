# FaceRestore AI

A web app that restores blurry, old and low-quality face photos using a GAN
(Generative Adversarial Network). Upload a photo, compare before and after, and
download the result.

**Live demo: https://hamza5849-face-restore-ai.hf.space**

## Features

- Restores every face it finds in a photo
- Shows the original and restored photos together
- Downloads the result as a PNG
- Strength slider to stay closer to the original face
- Keeps black-and-white photos black and white
- Doubles the size of photos up to 2048 pixels
- Works offline after the first start, with or without a GPU
- Processes photos in memory and never saves them

## How it works

```mermaid
flowchart TD
    A[Upload a photo] --> B[Check the file]
    B --> C[Find each face]
    C --> D[Straighten and crop to 512 x 512]
    D --> E[Restore the face with the GAN]
    E --> F[Blend the face back into the photo]
    F --> G[Show before and after]
```

The GAN is GFPGAN v1.4. It has three main parts:

| Part | Job |
|---|---|
| U-Net | Removes damage and reads the shape and features of the face |
| StyleGAN2 generator | Draws realistic eyes, skin and hair |
| SFT layers | Connect the two, so the result still looks like the person in the photo |

## Built with

| Part | Tools |
|---|---|
| AI model | GFPGAN v1.4, PyTorch |
| Face detection and blending | facexlib (RetinaFace, ParseNet), OpenCV |
| Server | Python, Flask |
| Web page | React, Vite |

## Project structure

```text
backend/
  app.py                      Flask server
  restoration.py              Loads the model, checks and restores photos
frontend/src/
  App.jsx                     The web page
  api.js                      Sends photos to the server
gfpgan/
  utils.py                    Finds, restores and blends faces
  archs/
    gfpganv1_clean_arch.py    The GFPGAN network (U-Net and SFT)
    stylegan2_clean_arch.py   The StyleGAN2 generator
inputs/                       Sample photos
space/                        Files for the live demo
tests/                        Automatic tests
inference_gfpgan.py           Command-line tool
```
