from pathlib import Path
import pandas as pd


def main() -> None:
    events_path = Path("results/events.csv")
    df = pd.read_csv(events_path)

    closest_row = df.loc[df["R_km"].idxmin()]
    strongest_row = df.loc[df["M"].idxmax()]

    lines = []
    for _, row in df.iterrows():
        lines.append(
            f"{row['event']}: t_P={row['t_P_s']:.2f} s, t_S={row['t_S_s']:.2f} s, "
            f"R={row['R_km']:.2f} km, origin={row['t_origin_s']:.2f} s, "
            f"PGV={row['PGV_cm_s']:.4f} cm/s, M={row['M']:.2f}"
        )

    lines.append("")
    lines.append(f"Close earthquake: {closest_row['event']} (R = {closest_row['R_km']:.2f} km)")
    lines.append(f"Stronger earthquake: {strongest_row['event']} (M = {strongest_row['M']:.2f})")

    out_path = Path("results/report.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()