from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def bandpass(x: np.ndarray, fs: float, a: float, b: float) -> np.ndarray:
    n = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(n, d=1.0 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0.0
    return np.fft.ifft(X).real


def envelope(x: np.ndarray, fs: float, win_s: float = 0.5) -> np.ndarray:
    w = max(1, int(round(win_s * fs)))
    kernel = np.ones(w) / w
    return np.convolve(np.abs(x), kernel, mode="same")


def analyse(csv_file: str) -> dict:
    v_P = 6.2  # km/s
    v_S = 3.6  # km/s
    a_hz = 0.5
    b_hz = 8.0

    df = pd.read_csv(csv_file)
    t = df["time_s"].to_numpy()
    Z = df["Z"].to_numpy()
    N = df["N"].to_numpy()
    E = df["E"].to_numpy()
    fs = 1.0 / (t[1] - t[0])
    Z_clean = bandpass(Z, fs, a_hz, b_hz)
    N_clean = bandpass(N, fs, a_hz, b_hz)
    E_clean = bandpass(E, fs, a_hz, b_hz)
    H_clean = np.sqrt(N_clean**2 + E_clean**2)
    env_Z = envelope(Z_clean, fs, 0.5)
    env_H = envelope(H_clean, fs, 0.5)
    idx_P = int(np.argmax(env_Z > 0.05 * np.max(env_Z)))
    t_P = float(t[idx_P])

    start_S = int(np.argmax(t >= t_P + 2.0))
    idx_S_rel = int(np.argmax(env_H[start_S:] > 0.10 * np.max(env_H)))
    t_S = float(t[start_S + idx_S_rel])

    peaks, _ = find_peaks(env_H)
    t_max_H = float(t[peaks[np.argmax(env_H[peaks])]]) if len(peaks) > 0 else float(t[np.argmax(env_H)])
    R_km = float((t_S - t_P) / (1.0 / v_S - 1.0 / v_P))
    t_origin = float(t_P - R_km / v_P)
    pgv_cm_s = float(np.max(np.sqrt(N**2 + E**2)) * 100.0)
    M = float((np.log10(pgv_cm_s) + np.log10(R_km) + 1.0) / 0.55)

    return {
        "event": Path(csv_file).stem,
        "t_P_s": t_P,
        "t_S_s": t_S,
        "t_max_H_s": t_max_H,
        "R_km": R_km,
        "t_origin_s": t_origin,
        "PGV_cm_s": pgv_cm_s,
        "M": M,
    }


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        analyse("data/seismogram_A.csv"),
        analyse("data/seismogram_B.csv"),
    ]
    pd.DataFrame(rows).to_csv(out_dir / "events.csv", index=False)


if __name__ == "__main__":
    main()