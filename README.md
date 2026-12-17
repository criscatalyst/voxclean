<p align="center">
  <img src="assets/before-after.png" alt="voxclean: raw recording vs voxclean, waveform and spectrogram" width="100%">
</p>

<p align="center">
  <b>Make your voice sound like a pro studio cleaned it. One command, on your own machine, free.</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-ffd23f?style=flat-square" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-0b0b0d?style=flat-square" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/runs-100%25%20offline-0b0b0d?style=flat-square" alt="Runs offline">
  <img src="https://img.shields.io/badge/output--14%20LUFS-social%20ready-0b0b0d?style=flat-square" alt="-14 LUFS">
</p>

---

## Why I built this

I've been obsessed with how Nick Saraev sounds in his videos for a long time.

Every word sits at the same level. No boomy room, no peaks that make you turn the volume down.

So I dug into what he runs his audio through. It's a paid cloud tool. You upload every file, you pay for the minutes, you wait.

I wanted that exact sound on every video I post. Without uploading anything and without a meter running.

So I cloned it with Claude Code.

I ran my own raw recordings through the original tool, measured exactly what it changed, and fitted an open chain of filters until the two outputs matched. On clean voice the two outputs land within 1 LU of each other almost everywhere (numbers below).

This is that chain. Now it's yours too.

## Quick start

You need Python 3.9+ and [ffmpeg](https://ffmpeg.org/download.html) (`brew install ffmpeg` on Mac).

```bash
pip install git+https://github.com/criscatalyst/voxclean
```

```bash
voxclean my-video.mp4
```

That's it. You get `my-video_voxclean.mp4` next to the original. The picture is copied bit for bit, only the audio changes.

It works on audio files too:

```bash
voxclean voice.wav -o voice-clean.wav
voxclean podcast.m4a --lufs -16          # different loudness target
voxclean noisy-take.mov --denoise 12     # force 12 dB of noise reduction
voxclean clean-take.mov --denoise off    # never denoise
```

Every run prints what it measured and what it did:

```json
{"snr_db": 71.9, "denoise_db": 0.0, "lufs": -13.88, "true_peak_dbtp": -0.9, "output": "my-video_voxclean.mp4"}
```

A 70-second reel takes about 5 seconds on a MacBook Pro.

## What it does to your voice

Five steps, in this order. Every number was fitted on real recordings, not picked by ear.

| Step | What it does | Why you hear it |
|---|---|---|
| **High-pass** | Zero-phase Butterworth at 54 Hz | Rumble and desk bumps go away, the voice keeps its weight. Zero-phase means no smeared transients |
| **Denoise** (auto) | Wiener filter with the noise profile learned from your pauses | Kicks in only when the recording is really noisy (SNR under 35 dB). After cleaning it adds a little air on top so the voice doesn't sound dull |
| **Leveler** | Looks a few seconds ahead and rides the gain of each section | Quiet takes come up, loud takes come down. Like an engineer on the fader |
| **Compressor** | Fast, gentle (2.3:1, 3 ms attack, 68 ms release) | Tames the single words that jump out |
| **Loudness + limiter** | ITU BS.1770 loudness and a 4x oversampled true-peak limiter | Lands at the -14 LUFS every platform expects, never clips |

## How close is it to the original

I tested it on 5 of my own recordings, against the paid tool's output for the exact same files. Two of them were never used to fit the parameters.

The main number is **audible difference**: how many 400 ms windows differ in loudness by more than 1 LU. Below 1 LU you can't hear a level change on speech.

| Recording | Audible difference | Raw file vs original (for scale) | Spectrum difference | Null test |
|---|---|---|---|---|
| Sponsored reel, rough cut | 3.6% | 54.4% | 0.29 dB | -24.3 dB |
| Call to action | 0.0% | 9.1% | 0.30 dB | -27.3 dB |
| Talking head, 60 s | 2.6% | 43.6% | 0.22 dB | -25.1 dB |
| **Reel, never seen in fitting** | **0.0%** | 16.3% | 0.30 dB | -22.8 dB |
| **Reel, never seen in fitting** | **1.1%** | 20.7% | 0.22 dB | -24.3 dB |

Loudness lands within 0.1 LU of the original and the true peak matches exactly.

**Honest limits:**

- It's tuned on one voice: mine, male, recorded on an iPhone in a quiet room. Other voices should work well but I haven't measured them yet.
- The denoiser was fitted on one noisy example (hum and fan noise added to a clean take). On real noisy rooms, try it and tell me how it goes.
- It's not bit-identical. The original uses its own ML model to decide where one section ends and the next begins, so the leveler lands a few tenths of a dB apart in places.
- Memory grows with length: about 0.27 GB per minute of audio. A 40-minute video needs around 10 GB of RAM.

## Use it from Python

```python
import soundfile as sf
import voxclean

x, sr = sf.read("voice.wav", always_2d=True, dtype="float32")
y, info = voxclean.process(x, sr)                 # defaults: -14 LUFS, -1 dBTP, auto denoise
y, info = voxclean.process(x, sr, dict(target_lufs=-16, denoise="off"))
sf.write("voice-clean.wav", y, sr, subtype="PCM_24")
```

All the fitted parameters live in `voxclean.PARAMS`, one dict at the top of the file. Change any of them per call.

## How it was built

No docs, no published numbers. Only before and after.

1. Ran the same raw files through the original tool.
2. Measured the difference: transfer function and phase for the filter, a 20 ms gain trace for the leveler and compressor, noise spectrum in the pauses for the denoiser.
3. Wrote a chain with free parameters and fitted them (Nelder-Mead and differential evolution) until the gain traces matched.
4. Checked it on recordings the fit had never seen.

The whole thing took one night of work with [Claude Code](https://claude.com/claude-code).

## Contributing

PRs are welcome, especially:

- results on other voices (female voices, kids, different mics)
- real noisy recordings where the denoiser does something weird
- a chunked mode so very long files use less memory
- a GPU or multi-core path for batch jobs

Open an issue with a short before/after clip and the JSON line voxclean printed.

## License

[MIT](LICENSE). Use it in your videos, your podcast, your product. No credit needed, but a star helps.

---

<p align="center">
  Built by <a href="https://instagram.com/criscatalyst">Cris Capasso</a>.<br>
  Follow <a href="https://instagram.com/criscatalyst">@criscatalyst</a> for daily AI systems to grow your business.
</p>
