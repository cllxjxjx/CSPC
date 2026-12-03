import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.signal import spectrogram
d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
N = d["N"].to_numpy()
E = d["E"].to_numpy()

fs = 1.0 / (t[1] - t[0])


Z_mm, N_mm, E_mm = Z * 1000.0, N * 1000.0, E * 1000.0


fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for ax, sig, label in zip(axes, [Z_mm, N_mm, E_mm], ["Z (mm/s)", "N (mm/s)", "E (mm/s)"]):
    ax.plot(t, sig, lw=0.6)
    ax.set_ylabel(label)
axes[-1].set_xlabel("Time (s)")
fig.suptitle("Seismogram A — All Channels")
plt.tight_layout()
plt.savefig("step1_channels.png", dpi=150)
plt.close()

m60 = t <= 60.0
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for ax, sig, label in zip(axes, [Z_mm[m60], N_mm[m60], E_mm[m60]], ["Z (mm/s)", "N (mm/s)", "E (mm/s)"]):
    ax.plot(t[m60], sig, lw=0.8)
    ax.set_ylabel(label)
axes[-1].set_xlabel("Time (s)")
fig.suptitle("Seismogram A — First 60 s (Quiet Window)")
plt.tight_layout()
plt.savefig("step1_zoom_60s.png", dpi=150)
plt.close()
N_pts = len(Z)
X = np.fft.fft(Z)
freqs = np.fft.fftfreq(N_pts, d=1.0 / fs)
amp = np.abs(X) / N_pts * 2.0
fig, axes = plt.subplots(2, 1, figsize=(10, 6))
axes[0].plot(np.arange(N_pts), amp, lw=0.6)
axes[0].set_xlabel("Sample index")
axes[0].set_ylabel("Amplitude (m/s)")
axes[0].set_title("FFT Amplitude vs. Index")
axes[1].plot(freqs, amp, lw=0.6)
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude (m/s)")
axes[1].set_title("FFT Amplitude vs. Frequency (fftfreq)")
plt.tight_layout()
plt.savefig("step2a_spectrum.png", dpi=150)
plt.close()
q_mask = t <= 60.0
Zq = Z[q_mask]
Nq = len(Zq)
Xq = np.fft.fft(Zq)
fq = np.fft.fftfreq(Nq, d=1.0 / fs)
amp_q = np.abs(Xq) / Nq * 2.0

pos_all = freqs > 0
pos_q = fq > 0

fig, ax = plt.subplots(figsize=(9, 5))
ax.loglog(fq[pos_q], amp_q[pos_q], lw=0.8, label="Quiet (0–60 s)")
ax.loglog(freqs[pos_all], amp[pos_all], lw=0.8, alpha=0.8, label="Whole record")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude (m/s)")
ax.set_title("Positive-Frequency Amplitude Spectrum (Log-Log)")
ax.legend()
plt.tight_layout()
plt.savefig("step2b_loglog.png", dpi=150)
plt.close()
reconstructed = np.fft.ifft(np.fft.fft(Z)).real
print("Matches Z:", np.allclose(reconstructed, Z))
def bandpass(x, fs, a, b):
    n = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(n, d=1.0 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0.0
    return np.fft.ifft(X).real

Z_clean = bandpass(Z, fs, 0.5, 10.0)
N_clean = bandpass(N, fs, 0.5, 10.0)
E_clean = bandpass(E, fs, 0.5, 10.0)
z_removed = Z - Z_clean
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, z_removed * 1000.0, lw=0.7)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Removed Z (mm/s)")
ax.set_title("Removed Signal (Z - Z_clean) Outside 0.5–10 Hz")
plt.tight_layout()
plt.savefig("step3c_removed.png", dpi=150)
plt.close()
def moving_envelope(x, fs, win_s):
    w = max(1, int(round(win_s * fs)))
    kernel = np.ones(w) / w
    return np.convolve(np.abs(x), kernel, mode="same")

H_clean = np.sqrt(N_clean**2 + E_clean**2)
env_Z_05 = moving_envelope(Z_clean, fs, 0.5)
env_H_05 = moving_envelope(H_clean, fs, 0.5)
env_Z_short = moving_envelope(Z_clean, fs, 0.05)
env_Z_long = moving_envelope(Z_clean, fs, 5.0)
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
axes[0].plot(t, env_Z_short * 1000.0, lw=0.7, alpha=0.8, label="0.05 s")
axes[0].plot(t, env_Z_05 * 1000.0, lw=1.0, label="0.5 s")
axes[0].plot(t, env_Z_long * 1000.0, lw=1.2, label="5.0 s")
axes[0].set_ylabel("Z Envelope (mm/s)")
axes[0].set_title("Window Length Comparison on Filtered Z")
axes[0].legend()
axes[1].plot(t, env_Z_05 * 1000.0, lw=1.0, label="Filtered Z (0.5 s)")
axes[1].plot(t, env_H_05 * 1000.0, lw=1.0, label="Filtered Horizontal (0.5 s)")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Envelope (mm/s)")
axes[1].set_title("Filtered Z vs. Horizontal Envelope (0.5 s)")
axes[1].legend()
plt.tight_layout()
plt.savefig("step4_envelopes.png", dpi=150)
plt.close()

idx_P = int(np.argmax(env_Z_05 > 0.05 * np.max(env_Z_05)))
t_P = t[idx_P]

start_S_idx = int(np.argmax(t >= t_P + 2.0))
idx_S_rel = int(np.argmax(env_H_05[start_S_idx:] > 0.10 * np.max(env_H_05)))
idx_S = start_S_idx + idx_S_rel
t_S = t[idx_S]

peaks, _ = find_peaks(env_H_05)
idx_max_H = peaks[np.argmax(env_H_05[peaks])]
t_max_H = t[idx_max_H]

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for ax, sig, label in zip(axes, [Z_mm, N_mm, E_mm], ["Z (mm/s)", "N (mm/s)", "E (mm/s)"]):
    ax.plot(t, sig, lw=0.6)
    ax.axvline(t_P, color="r", ls="--", lw=1.2, label="t_P")
    ax.axvline(t_S, color="k", ls="-.", lw=1.2, label="t_S")
    ax.axvline(t_max_H, color="g", ls=":", lw=1.2, label="H peak")
    ax.set_ylabel(label)
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("Time (s)")
fig.suptitle("P and S Wave Arrivals")
plt.tight_layout()
plt.savefig("step5_arrivals.png", dpi=150)
plt.close()
v_P = 6.2  
v_S = 3.6  
R_km = (t_S - t_P) / (1.0 / v_S - 1.0 / v_P)
dR_for_1s = 1.0 / (1.0 / v_S - 1.0 / v_P)
t_origin = t_P - R_km / v_P


f_spec, ts_spec, S_spec = spectrogram(Z, fs=fs, nperseg=256)
f_mask = f_spec <= 10.0

fig, ax = plt.subplots(figsize=(10, 5))
pcm = ax.pcolormesh(ts_spec, f_spec[f_mask], 10.0 * np.log10(S_spec[f_mask, :]), shading="auto")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Frequency (Hz)")
ax.set_title("Spectrogram of Raw Z Channel (0–10 Hz)")
fig.colorbar(pcm, ax=ax, label="Power (dB)")
plt.tight_layout()
plt.savefig("step7_spectrogram.png", dpi=150)
plt.close()
H_raw_cm_s = np.sqrt(N**2 + E**2) * 100.0  
pgv_cm_s = float(np.max(H_raw_cm_s))
magnitude = float((np.log10(pgv_cm_s) + np.log10(R_km) + 1.0) / 0.55)
