#!/usr/bin/env python3
"""voxclean: studio-grade voice cleanup that runs on your machine.

Chain (every number was fitted on before/after pairs of real recordings):
  1. zero-phase Butterworth high-pass (~54 Hz)
  2. spectral denoise, only when the recording is actually noisy (SNR < 35 dB)
  3. slow look-ahead leveler: evens out loud and quiet takes
  4. fast compressor on the peaks
  5. BS.1770 loudness normalization + 4x oversampled true-peak limiter

usage:
  voxclean input.(mp4|mov|wav|flac|m4a) [-o output] [--lufs -13.87] [--tp -0.9] [--denoise auto|off|<dB>]
A video in gives a video out: the picture is copied untouched, only the audio changes.
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
import soundfile as sf
from numba import njit
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

# Fitted on 5 voice recordings (2026-12-18). target_lufs -13.87 with this meter reads about
# -13.8 LUFS in ffmpeg ebur128 / pyloudnorm: the "-14 LUFS" social media target as it really ships.
PARAMS = dict(
    hp_fc=54.0, hp_order=3,
    hop_ms=5.0,
    lev_band=(300.0, 3000.0), lev_win=0.02, lev_pow=0.97, lev_gate=-20.08,
    lev_sigma=3.679, lev_sigma2=7.68, lev_wide=0.328,
    lev_strength=1.045, lev_min=-6.0, lev_max=6.0, lev_smooth=0.227,
    comp_thr=4.457, comp_ratio=2.321, comp_knee=7.282,
    comp_att=0.00316, comp_rel=0.0683, comp_win=0.00935,
    target_lufs=-13.87, max_tp=-0.9,
    lim_look=0.0015, lim_rel=0.05,
    denoise='auto',
)


# ---------------------------------------------------------------- helpers
def _frames_rms(x, sr, hop, win):
    h = int(sr * hop); w = max(int(sr * win), 1)
    p = uniform_filter1d(x * x, w, mode='nearest')
    return 10 * np.log10(p[np.arange(0, len(x), h)] + 1e-12), h


@njit(cache=True)
def _onepole(env, att_a, rel_a):
    out = np.empty_like(env); s = 0.0
    for i in range(len(env)):
        v = env[i]
        a = att_a if v < s else rel_a
        s = a * s + (1 - a) * v
        out[i] = s
    return out


@njit(cache=True)
def _release(gmin, a):
    g = gmin.copy()
    for i in range(1, len(g)):
        g[i] = gmin[i] if gmin[i] < g[i - 1] else a * g[i - 1] + (1 - a) * gmin[i]
    return g


def _true_peak(y, chunk=480000, pad=64):
    """per-sample true peak (4x oversampling), in chunks so long files stay light."""
    out = np.empty(len(y), np.float32)
    for s in range(0, len(y), chunk):
        a = max(s - pad, 0); b = min(s + chunk + pad, len(y))
        up = signal.resample_poly(y[a:b], 4, 1, axis=0)
        pk = np.abs(up).max(1)
        pk = pk[:(len(pk) // 4) * 4].reshape(-1, 4).max(1)
        out[s:min(s + chunk, len(y))] = pk[s - a:s - a + min(chunk, len(y) - s)]
    return out


def loudness(y, sr):
    """integrated loudness, ITU-R BS.1770-4 (K-weighting, 400 ms blocks at 75% overlap, -70 LUFS and -10 LU gates)."""
    # K-weighting coefficients for any sample rate
    import math
    G, Q, fc = 4.0, 1 / math.sqrt(2), 1681.974450955533
    A = 10 ** (G / 40); w0 = 2 * math.pi * fc / sr; al = math.sin(w0) / (2 * Q)
    b1 = [A * ((A + 1) + (A - 1) * math.cos(w0) + 2 * math.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * math.cos(w0)),
          A * ((A + 1) + (A - 1) * math.cos(w0) - 2 * math.sqrt(A) * al)]
    a1 = [(A + 1) - (A - 1) * math.cos(w0) + 2 * math.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * math.cos(w0)),
          (A + 1) - (A - 1) * math.cos(w0) - 2 * math.sqrt(A) * al]
    fc2, Q2 = 38.13547087602444, 0.5003270373238773
    w2 = 2 * math.pi * fc2 / sr; al2 = math.sin(w2) / (2 * Q2)
    b2 = [(1 + math.cos(w2)) / 2, -(1 + math.cos(w2)), (1 + math.cos(w2)) / 2]
    a2 = [1 + al2, -2 * math.cos(w2), 1 - al2]
    sos = np.array([b1 + a1, b2 + a2]); sos[:, :3] /= sos[:, 3:4]; sos[:, 3:] /= sos[:, 3:4]
    hop = int(0.1 * sr); nb = len(y) // hop
    e = np.zeros(nb)
    for c in range(y.shape[1]):
        z = signal.sosfilt(sos, y[:, c]).astype(np.float64)
        e += (z[:nb * hop] ** 2).reshape(nb, hop).mean(1)
    blk = np.convolve(e, np.ones(4) / 4, 'valid')  # 400 ms blocks, 100 ms hop
    L = -0.691 + 10 * np.log10(blk + 1e-20)
    g = blk[L > -70]
    rel = -0.691 + 10 * np.log10(g.mean()) - 10
    return float(-0.691 + 10 * np.log10(g[-0.691 + 10 * np.log10(g) > rel].mean()))


# ---------------------------------------------------------------- 2. denoise
def estimate_snr(x, sr):
    m = x.mean(1)
    w = int(sr * 0.05); n = len(m) // w
    l = 10 * np.log10((m[:n * w].reshape(n, w) ** 2).mean(1) + 1e-14)
    sig = 10 * np.log10(np.mean(10 ** (l[l > np.percentile(l, 95) - 15] / 10)))
    return sig - np.percentile(l, 5)


def auto_amount(snr):
    """noise reduction in dB: clean recordings are left alone, SNR 25 dB gets ~20 dB off the floor."""
    return 0.0 if snr >= 35 else float(np.clip(47 - snr, 6, 30))


def denoise(x, sr, amount_db, nfft=2048, hop=512, alpha=0.98, pause_pct=15, beta=1.4, hf_lift=3.0, lf_cut=3.0):
    """decision-directed Wiener filter with the noise profile taken from the pauses; floor = amount_db.
    After cleaning, the voice gets +3 dB of air (10-13 kHz) and -3 dB of mud (95-165 Hz), only where
    there is speech, so a denoised voice doesn't sound dull."""
    floor = 10 ** (-amount_db / 20)
    f, _, Z = signal.stft(x.mean(1), sr, nperseg=nfft, noverlap=nfft - hop)
    P = np.abs(Z) ** 2
    fe = 10 * np.log10(P.sum(0) + 1e-14)
    N = np.median(P[:, fe <= np.percentile(fe, pause_pct)], axis=1) * beta
    gam = P / (N[:, None] + 1e-20)
    G = np.ones_like(P); prev = np.ones(P.shape[0])
    for k in range(P.shape[1]):
        post = np.maximum(gam[:, k] - 1, 0)
        xi = alpha * prev ** 2 * gam[:, k - 1] + (1 - alpha) * post if k else post
        g = np.maximum(np.maximum(xi, 1e-3) / (1 + np.maximum(xi, 1e-3)), floor)
        G[:, k] = g; prev = g
    G = np.maximum(signal.convolve2d(G, np.ones((3, 3)) / 9, mode='same', boundary='symm'), floor)
    lf = np.log2(f + 1)
    sh = np.interp(lf, np.log2([1, 3000, 6000, 10000, 13000, 16000, 24000]), [0, 0, .6, 1, 1, .5, 0]) * hf_lift
    lo = np.interp(lf, np.log2([1, 80, 95, 165, 200, 24000]), [0, 0, -1, -1, 0, 0]) * lf_cut
    pres = np.clip((G - floor) / (1 - floor), 0, 1)
    G = G * 10 ** ((sh[:, None] * pres + lo[:, None]) / 20)
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        _, _, Zc = signal.stft(x[:, c], sr, nperseg=nfft, noverlap=nfft - hop)
        _, yc = signal.istft(Zc * G, sr, nperseg=nfft, noverlap=nfft - hop)
        out[:, c] = yc[:len(x)]
    return out


# ---------------------------------------------------------------- 3+4. leveler + compressor
def gain_curve(mono, sr, P):
    hop = P['hop_ms'] / 1000
    bp = signal.butter(2, P['lev_band'], 'bandpass', fs=sr, output='sos')
    lvl, h = _frames_rms(signal.sosfiltfilt(bp, mono), sr, hop, P['lev_win'])
    speech = lvl > np.percentile(lvl, 95) + P['lev_gate']
    p = P['lev_pow']
    ref = 10 * np.log10(np.mean(10 ** (p * lvl[speech] / 10))) / p
    # local speech level: a narrow gaussian plus a wide one that acts as a prior where there is little speech
    s1, s2 = P['lev_sigma'] / hop, P['lev_sigma2'] / hop
    k1 = signal.windows.gaussian(int(s1 * 8) | 1, s1); k2 = signal.windows.gaussian(int(s2 * 8) | 1, s2)
    n = max(len(k1), len(k2)); k = np.zeros(n)
    k[(n - len(k1)) // 2:(n - len(k1)) // 2 + len(k1)] += k1 / k1.sum()
    k[(n - len(k2)) // 2:(n - len(k2)) // 2 + len(k2)] += P['lev_wide'] * k2 / k2.sum()
    conv = lambda z: signal.fftconvolve(z, k, mode='full')[(n - 1) // 2:(n - 1) // 2 + len(z)]
    num = conv(np.where(speech, 10 ** (p * (lvl - ref) / 10), 0)); den = conv(speech.astype(float))
    L = np.where(den > 1e-3, 10 * np.log10(num / np.maximum(den, 1e-6) + 1e-12) / p + ref, ref)
    g_slow = np.clip(-P['lev_strength'] * (L - ref), P['lev_min'], P['lev_max'])
    ns = max(int(P['lev_smooth'] / hop), 1)
    g_slow = uniform_filter1d(uniform_filter1d(g_slow, ns, mode='nearest'), ns, mode='nearest')
    # fast compressor on the leveled signal (threshold relative to the average speech level)
    lc, _ = _frames_rms(mono, sr, hop, P['comp_win'])
    l50, _ = _frames_rms(mono, sr, hop, 0.05)
    cref = 10 * np.log10(np.mean(10 ** (l50[l50 > np.percentile(l50, 95) + P['lev_gate']] / 10)))
    over = lc + g_slow - cref - P['comp_thr']
    R, W = P['comp_ratio'], P['comp_knee']
    gr = np.where(over <= -W / 2, 0.0, np.where(over >= W / 2, over * (1 / R - 1), (1 / R - 1) * (over + W / 2) ** 2 / (2 * W)))
    gr = _onepole(gr, np.exp(-hop / P['comp_att']), np.exp(-hop / P['comp_rel']))
    g = g_slow + gr
    return np.interp(np.arange(len(mono), dtype=np.float32), np.arange(len(g)) * h, g).astype(np.float32)


# ---------------------------------------------------------------- 5. limiter true-peak
def tp_limit(y, sr, ceil_db, look, rel):
    ceil = 10 ** (ceil_db / 20); L = max(int(look * sr), 1)
    for i in range(5):
        pk = _true_peak(y)
        if pk.max() <= ceil * 1.001:
            break
        need = np.minimum(1.0, ceil * 0.998 ** i / np.maximum(pk, 1e-9)).astype(np.float32)  # tighten only if one pass wasn't enough
        del pk
        gmin = minimum_filter1d(need, 2 * L + 1)
        g = _release(gmin, np.float32(np.exp(-1 / (rel * sr))))
        g = np.minimum(uniform_filter1d(np.minimum(g, gmin), L, mode='nearest'), 1.0)
        y *= g[:, None]
    return y


# ---------------------------------------------------------------- chain
def process(x, sr, params=None):
    """x: float array (samples, channels). Returns (y, info)."""
    P = dict(PARAMS); P.update(params or {})
    if x.ndim == 1:
        x = x[:, None]
    hp = signal.butter(P['hp_order'], P['hp_fc'], 'highpass', fs=sr, output='sos')
    y = np.empty(x.shape, np.float32)
    for c in range(x.shape[1]):
        y[:, c] = signal.sosfiltfilt(hp, x[:, c])
    del x
    snr = estimate_snr(y, sr)
    amt = auto_amount(snr) if P['denoise'] == 'auto' else (0.0 if P['denoise'] == 'off' else float(P['denoise']))
    if amt > 0:
        y = denoise(y, sr, amt)
    y *= (10 ** (gain_curve(y.mean(1, dtype=np.float64), sr, P) / 20))[:, None]
    for _ in range(2):
        y *= np.float32(10 ** ((P['target_lufs'] - loudness(y, sr)) / 20))
        y = tp_limit(y, sr, P['max_tp'], P['lim_look'], P['lim_rel'])
    info = dict(snr_db=round(float(snr), 1), denoise_db=round(amt, 1),
                lufs=round(loudness(y, sr), 2),
                true_peak_dbtp=round(float(20 * np.log10(_true_peak(y).max())), 2))
    return y, info


# ---------------------------------------------------------------- CLI
VIDEO = {'.mp4', '.mov', '.m4v', '.mkv', '.webm'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('-o', '--output')
    ap.add_argument('--lufs', type=float, default=PARAMS['target_lufs'], help='target loudness (default reads as -14 LUFS on most meters)')
    ap.add_argument('--tp', type=float, default=PARAMS['max_tp'], help='true-peak ceiling in dBTP')
    ap.add_argument('--denoise', default='auto', help="auto (default) | off | reduction in dB")
    a = ap.parse_args()
    src = os.path.abspath(a.input); base, ext = os.path.splitext(src)
    is_video = ext.lower() in VIDEO
    out = a.output or (base + '_voxclean' + (ext if is_video else '.wav'))
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, 'in.wav')
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src, '-vn', '-ar', '48000', '-c:a', 'pcm_f32le', wav], check=True)
        x, sr = sf.read(wav, always_2d=True, dtype='float32')
        y, info = process(x, sr, dict(target_lufs=a.lufs, max_tp=a.tp, denoise=a.denoise))
        if is_video:
            clean = os.path.join(td, 'clean.wav'); sf.write(clean, y, sr, subtype='FLOAT')
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src, '-i', clean, '-map', '0:v', '-map', '1:a',
                            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', out], check=True)
        else:
            sf.write(out, y, sr, subtype='PCM_24')
    info['output'] = out
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
