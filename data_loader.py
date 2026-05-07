import numpy as np
import pandas as pd
import os


def preprocess_files(file_configs):
    """
    Load, clean, and concatenate driving cycle segments from OBD-logged Excel files.

    For each file and each time window, the function:
      - strips repeated header rows and parses the GPS timestamp
      - resamples to strict 1 Hz, interpolates short gaps, smooths integer-quantised
        speed with a 3-sample centred rolling average
      - converts speed to m/s and derives clipped acceleration in m/s²

    Consecutive segments (within a file or across files) are separated by a
    10-second idle gap (zeros) before concatenation.

    Parameters
    ----------
    file_configs : list of dict
        Each dict must contain:
            'path'    : str  — path to the .xlsx OBD log file
            'windows' : list of (start_str, end_str) tuples
                        where each string is an ISO-format datetime
                        e.g. '2026-04-30 12:18:00'

    Returns
    -------
    speed_ms : np.ndarray, shape (N,)
        Vehicle speed in m/s at 1 Hz.
    accel_ms2 : np.ndarray, shape (N,)
        Longitudinal acceleration in m/s², clipped to [-3.0, 3.0].
    """
    IDLE_GAP = 10
    gap_speed = np.zeros(IDLE_GAP)
    gap_accel = np.zeros(IDLE_GAP)

    all_segments_speed = []   # one entry per window across all files
    all_segments_accel = []
    total_segments = 0

    for file_cfg in file_configs:
        file_path = file_cfg['path']
        windows = file_cfg['windows']

        print(f"Loading: {os.path.basename(file_path)}")

        df = pd.read_excel(file_path)

        # Remove repeated header rows embedded in the data
        df = df[df['GPS Time'] != 'GPS Time'].copy()

        # Parse GPS timestamp (timezone suffix handled by the explicit format string)
        df['timestamp'] = pd.to_datetime(
            df['GPS Time'],
            format='%a %b %d %H:%M:%S GMT+05:30 %Y',
            errors='coerce'
        )

        df['speed_kmh'] = pd.to_numeric(
            df['ECU(7E9): Speed (OBD)(km/h)'],
            errors='coerce'
        )

        df = df.dropna(subset=['timestamp', 'speed_kmh'])
        df = df.sort_values('timestamp').reset_index(drop=True)

        file_speed_segs = []
        file_accel_segs = []

        for win_idx, (start_str, end_str) in enumerate(windows):
            start_ts = pd.Timestamp(start_str)
            end_ts = pd.Timestamp(end_str)

            print(f"  Window {win_idx + 1}: {start_str} to {end_str}")

            mask = (df['timestamp'] >= start_ts) & (df['timestamp'] <= end_ts)
            win_df = df.loc[mask, ['timestamp', 'speed_kmh']].copy()

            print(f"    Raw rows in window: {len(win_df)}")

            win_df = win_df.set_index('timestamp').resample('1s').mean()

            print(f"    After resample to 1Hz: {len(win_df)} rows")

            win_df['speed_kmh'] = win_df['speed_kmh'].interpolate(
                method='linear', limit=3
            )
            win_df = win_df.dropna()

            print(f"    After interpolation: {len(win_df)} rows")

            duration_min = len(win_df) / 60.0
            mean_speed_kmh = win_df['speed_kmh'].mean()
            print(f"    Segment duration: {duration_min:.1f} min, mean speed: {mean_speed_kmh:.1f} km/h")

            # Smooth integer-quantised speed before differencing
            win_df['speed_kmh'] = win_df['speed_kmh'].rolling(
                window=3, center=True, min_periods=1
            ).mean()

            speed_ms = win_df['speed_kmh'].values / 3.6

            accel_ms2 = np.diff(speed_ms, prepend=speed_ms[0])
            accel_ms2 = np.clip(accel_ms2, -3.0, 3.0)

            file_speed_segs.append(speed_ms)
            file_accel_segs.append(accel_ms2)
            total_segments += 1

        # Merge windows within this file, inserting idle gaps between them
        merged_speed = file_speed_segs[0]
        merged_accel = file_accel_segs[0]
        for i in range(1, len(file_speed_segs)):
            merged_speed = np.concatenate([merged_speed, gap_speed, file_speed_segs[i]])
            merged_accel = np.concatenate([merged_accel, gap_accel, file_accel_segs[i]])

        all_segments_speed.append(merged_speed)
        all_segments_accel.append(merged_accel)

    print(f"Concatenating {total_segments} segments with 10s idle gaps")

    # Merge across files, inserting idle gaps between them
    final_speed = all_segments_speed[0]
    final_accel = all_segments_accel[0]
    for i in range(1, len(all_segments_speed)):
        final_speed = np.concatenate([final_speed, gap_speed, all_segments_speed[i]])
        final_accel = np.concatenate([final_accel, gap_accel, all_segments_accel[i]])

    total_timesteps = len(final_speed)
    total_minutes = total_timesteps / 60.0
    total_km = np.sum(final_speed) / 1000.0  # 1 s per sample → metres, /1000 → km

    print(f"Final BDC: {total_timesteps} timesteps, {total_minutes:.1f} minutes, {total_km:.1f} km")

    # --- tuple validation snapshot ---
    n_preview = min(25, total_timesteps)
    print(f"\n{'='*50}")
    print(f"TUPLE VALIDATION (first/last {n_preview} samples)")
    print(f"{'='*50}")
    print(f"speed_ms  shape={final_speed.shape}  min={final_speed.min():.3f}  max={final_speed.max():.3f}  mean={final_speed.mean():.3f} m/s")
    print(f"  first {n_preview}: {np.round(final_speed[:n_preview], 3)}")
    print(f"  last  {n_preview}: {np.round(final_speed[-n_preview:], 3)}")
    print(f"accel_ms2 shape={final_accel.shape}  min={final_accel.min():.3f}  max={final_accel.max():.3f}  mean={final_accel.mean():.3f} m/s²")
    print(f"  first {n_preview}: {np.round(final_accel[:n_preview], 3)}")
    print(f"  last  {n_preview}: {np.round(final_accel[-n_preview:], 3)}")
    print(f"{'='*50}\n")

    return final_speed, final_accel


def load_bdc(speed_path, accel_path):
    """Load preprocessed BDC arrays from saved .npy files."""
    speed = np.load(speed_path)
    accel = np.load(accel_path)
    return speed, accel


if __name__ == '__main__':
    file_configs = [
        {
            'path': 'trackLog-2026-Apr-30_12-09-47.xlsx',
            'windows': [('2026-04-30 12:09:46', '2026-04-30 13:17:19')],
        }
    ]
    speed, accel = preprocess_files(file_configs)

    out_path = 'bdc_output.csv'
    pd.DataFrame({'speed_ms': speed, 'accel_ms2': accel}).to_csv(out_path, index_label='timestep')
    print(f"Saved {len(speed)} rows to {out_path}")
