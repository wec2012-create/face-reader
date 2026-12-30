# Face Reader (phone version)

A website that finds faces, guesses their expression, and recognises people you've added. All of it runs in the
browser: pictures, face data and names stay on the phone and are never uploaded.

Site: https://wec2012-create.github.io/face-reader/

## Notes
- People can only be saved by tapping a face, naming them, and confirming they agreed. Unknown faces are never saved.
- Expressions are guesses, and recognition can be wrong or fooled by a photo. Don't use it for locks, security, or
  decisions about people.
- Every push to `main` publishes the `app/` folder.
- If a file in `app/models` or the `.wasm` changes, update its size in `app/app.js` and raise `MODEL_CACHE`.
- Test: `python tools/test.py <photo folder> <output folder> [webkit|msedge] [live url]` (needs Playwright and the NASA
  photos named in the script).

## Models and libraries
| What | Source | Licence |
|---|---|---|
| Face detection, YuNet (input size made flexible) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| Face recognition, SFace (graph inputs tidied) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache 2.0 |
| Expression, HSEmotion `enet_b0_8_best_vgaf` | [HSE-asavchenko](https://github.com/HSE-asavchenko/face-emotion-recognition) | Apache 2.0; trained on AffectNet, a research dataset |
| ONNX Runtime Web 1.31.1 | [Microsoft](https://github.com/microsoft/onnxruntime) | MIT |
