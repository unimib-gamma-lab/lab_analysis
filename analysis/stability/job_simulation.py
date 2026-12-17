import math
import sys
from datetime import datetime, timedelta


def parse_datetime(date_str: str, time_str: str) -> datetime:
    """Parse date ('YYYY-MM-DD' or 'DD/MM/YYYY') and time ('HH:MM') into a datetime object."""
    date_str = date_str.strip()
    time_str = time_str.strip()
    for fmt in ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(f"{date_str} {time_str}", fmt)
        except ValueError:
            continue
    raise ValueError(f"Invalid date/time format: '{date_str} {time_str}'. Use YYYY-MM-DD (or DD/MM/YYYY) and HH:MM.")


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into hours and days."""
    total_hours = seconds / 3600.0
    days = seconds / 86400.0
    return f"{total_hours:6.2f} h ({days:5.2f} d)"


def get_window_seconds(start_dt: datetime, end_dt: datetime) -> float:
    """Validate and return the total available duration in seconds between start_dt and end_dt."""
    total_s = (end_dt - start_dt).total_seconds()
    if total_s <= 0:
        raise ValueError("End date/time must be strictly after start date/time.")
    return total_s


def simulate_multiphase_plan(
    phases: list[dict],
    start_dt: datetime,
    end_dt: datetime | None = None,
    initial_delay_s: int = 0,
    dead_time_pct: float = 0.0,
    cycle_overhead_s: float = 0.0,
    kb_per_file: float = 65.0,
    save_dir: str = r"C:\User\Compton_1_202627\job_data\winter_measurements",
    output_job_path: str | None = None,
    verbose: bool = True,
) -> str:
    """
    Simulate a multi-phase acquisition plan between start_dt and (optional) end_dt,
    and generate a ready-to-use MAESTRO .JOB script.

    Each phase dictionary supports:
      - name: str (e.g., "A")
      - capture_min or capture_s: int | float (preset acquisition time)
      - wait_min or pause_s: int | float (gap/pause between consecutive spectra; 0 = continuous)
      - loops: int | "auto" ("auto" fills remaining time up to end_dt)
      - duration_h or duration_days: int | float (alternative to 'loops' for fixed-duration phases)
      - preset_type: "REAL" or "LIVE" (default: "REAL")
    """
    window_s = get_window_seconds(start_dt, end_dt) if end_dt else None
    effective_start = start_dt + timedelta(seconds=initial_delay_s)

    if verbose:
        print("=" * 94)
        print("1. MULTI-PHASE ACQUISITION PLAN SIMULATION")
        print(f"   Job launch        : {start_dt.strftime('%Y-%m-%d %H:%M')}")
        if initial_delay_s > 0:
            print(
                f"   Initial delay     : {initial_delay_s} s ({initial_delay_s / 60.0:.1f} min) "
                f"-> First run at {effective_start.strftime('%Y-%m-%d %H:%M')}"
            )
        if end_dt and window_s is not None:
            print(f"   Target end        : {end_dt.strftime('%Y-%m-%d %H:%M')}  [Total window: {format_duration(window_s)}]")
        print(f"   Est. dead time    : {dead_time_pct:.1f}% (applies to LIVE presets) | Overhead: {cycle_overhead_s:.1f} s")
        print("=" * 94)

    total_seconds = float(initial_delay_s)
    total_files = 0
    current_time = effective_start

    job_lines = ["SET_DETECTOR 1", "STOP"]
    if initial_delay_s > 0:
        job_lines.append(f"WAIT {int(initial_delay_s)}")
    job_lines.append("")

    for phase in phases:
        name = phase["name"]
        preset_type = phase.get("preset_type", "REAL").upper()

        if "capture_s" in phase:
            capture_s = float(phase["capture_s"])
        elif "capture_min" in phase:
            capture_s = float(phase["capture_min"]) * 60.0
        else:
            raise ValueError(f"Phase '{name}' must define 'capture_s' or 'capture_min'.")

        if preset_type == "LIVE" and dead_time_pct < 99.0:
            effective_capture_s = capture_s / (1.0 - dead_time_pct / 100.0)
        else:
            effective_capture_s = capture_s

        if "pause_s" in phase:
            pause_s = max(0, int(round(float(phase["pause_s"]))))
        elif "wait_min" in phase:
            pause_s = max(0, int(round(float(phase["wait_min"]) * 60.0)))
        else:
            pause_s = 0

        cycle_s = effective_capture_s + pause_s + cycle_overhead_s

        # Determine number of loops from explicit count, phase duration, or "auto"
        loops_cfg = phase.get("loops")
        if isinstance(loops_cfg, str) and loops_cfg.lower() == "auto":
            if end_dt is None:
                raise ValueError(f"Phase '{name}' uses loops='auto', which requires end_dt.")
            remaining_s = max(0.0, (end_dt - current_time).total_seconds())
            loops = math.floor(remaining_s / cycle_s)
        elif "duration_h" in phase:
            loops = math.floor((float(phase["duration_h"]) * 3600.0) / cycle_s)
        elif "duration_days" in phase:
            loops = math.floor((float(phase["duration_days"]) * 86400.0) / cycle_s)
        elif loops_cfg is not None:
            loops = int(loops_cfg)
        else:
            raise ValueError(f"Phase '{name}' needs 'loops', 'duration_h', or 'duration_days'.")

        phase_duration_s = cycle_s * loops
        phase_end_time = current_time + timedelta(seconds=phase_duration_s)

        total_seconds += phase_duration_s
        total_files += loops

        counter_token = "$(Loop1)" if loops > 999 else "???"
        token_note = " [$(Loop1)]" if loops > 999 else ""
        cadence_str = f"cycle {cycle_s / 60.0:.1f}m" if pause_s > 0 else "continuous"
        pause_str = f" + {pause_s}s wait" if pause_s > 0 else ""

        if verbose:
            print(
                f"Phase {name:<3} | {loops:>4} loops x ({int(capture_s):>4}s {preset_type}{pause_str}) "
                f"[{cadence_str:<11}] -> {format_duration(phase_duration_s)} | Ends: {phase_end_time.strftime('%Y-%m-%d %H:%M')}{token_note}"
            )

        # Build MAESTRO .JOB block
        minutes_label = int(round(capture_s / 60.0))
        job_lines.append("SET_PRESET_CLEAR")
        job_lines.append(f"SET_PRESET_{preset_type} {int(capture_s)}")
        job_lines.append(f"LOOP {loops}")
        job_lines.append("    CLEAR")
        job_lines.append("    START")
        job_lines.append("    WAIT")
        job_lines.append(f'    DESCRIBE_SAMPLE "phase {name} {minutes_label} minutes - run {counter_token}"')
        job_lines.append(f'    SAVE "{save_dir}\\spectrum{name}{minutes_label}_{counter_token}.SPE"')
        if pause_s > 0:
            job_lines.append(f"    WAIT {int(pause_s)}")
        job_lines.append("END_LOOP")
        job_lines.append("")

        current_time = phase_end_time

    if verbose:
        disk_mb = (total_files * kb_per_file) / 1024.0
        print("-" * 94)
        print(
            f"TOTAL     | {total_files:>4} files | Total elapsed: {format_duration(total_seconds)} "
            f"| Est. size: {disk_mb:.1f} MB"
        )
        print(f"ACTUAL END| {current_time.strftime('%A, %Y-%m-%d at %H:%M')}")

        if end_dt:
            delta_s = (end_dt - current_time).total_seconds()
            if delta_s >= 0:
                print(f"MARGIN    | Finishes {delta_s / 60.0:.1f} min ({delta_s / 3600.0:.2f} h) BEFORE target end.")
            else:
                print(f"WARNING   | Exceeds target end by {abs(delta_s) / 60.0:.1f} min ({abs(delta_s) / 3600.0:.2f} h)!")
        print("=" * 94)

    job_script = "\n".join(job_lines)

    if output_job_path:
        with open(output_job_path, "w", encoding="ascii", newline="\r\n") as f:
            f.write(job_script)
        print(f"[OK] .JOB file written to: {output_job_path}")

    return job_script


def interactive_mode() -> None:
    """Interactive CLI planner where pressing Enter accepts the default value in [...]."""
    print("\n--- MAESTRO .JOB MULTI-PHASE INTERACTIVE PLANNER ---")
    print("(Press Enter to accept the default value shown in brackets)\n")

    s_date = input("Start date (YYYY-MM-DD or DD/MM/YYYY) [2026-12-23]: ").strip() or "2026-12-23"
    s_time = input("Start time (HH:MM)                      [18:00]     : ").strip() or "18:00"
    e_date = input("End date   (YYYY-MM-DD or DD/MM/YYYY) [2027-01-08]: ").strip() or "2027-01-08"
    e_time = input("End time   (HH:MM)                      [14:00]     : ").strip() or "14:00"

    start_dt = parse_datetime(s_date, s_time)
    end_dt = parse_datetime(e_date, e_time)
    total_s = get_window_seconds(start_dt, end_dt)
    print(f"\n-> Available window: {format_duration(total_s).strip()}\n")

    delay_min = float(input("Initial delay before first spectrum in MINUTES [0]: ").strip() or "0")
    initial_delay_s = max(0, round(delay_min * 60.0))
    if initial_delay_s >= total_s:
        raise ValueError("Initial delay must be shorter than the total available window.")
    if initial_delay_s > 0:
        print(f"-> Net window after initial delay: {format_duration(total_s - initial_delay_s).strip()}")

    preset_type = input("Preset type (REAL or LIVE) [REAL]: ").strip().upper() or "REAL"
    if preset_type not in ("REAL", "LIVE"):
        raise ValueError("Preset type must be REAL or LIVE.")

    dt = 0.0
    if preset_type == "LIVE":
        dt = float(input("Estimated average dead time in % [1.5]: ").strip() or "1.5")

    n_phases = int(input("How many phases do you want to configure? [2]: ").strip() or "2")
    phases = []
    phase_names = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    remaining_s = total_s - initial_delay_s

    for i in range(n_phases):
        p_name = phase_names[i] if i < len(phase_names) else f"P{i + 1}"
        print(f"\n--- Phase {p_name} (Remaining: {format_duration(remaining_s).strip()}) ---")
        cap_min = float(input("  Spectrum capture duration in MINUTES [15]: ").strip() or "15")
        eff_cap_min = cap_min / (1.0 - dt / 100.0) if (preset_type == "LIVE" and dt < 99.0) else cap_min

        default_wait = "0" if i == 0 else "45"
        while True:
            wait_min = float(
                input(f"  Wait/pause between spectra in MINUTES (0 = continuous) [{default_wait}]: ").strip()
                or default_wait
            )
            if wait_min >= 0:
                break
            print("  [!] Wait time cannot be negative.")

        total_cycle_min = eff_cap_min + wait_min
        print(f"  -> Resulting cycle: {total_cycle_min:.1f} min ({eff_cap_min:.1f}m capture + {wait_min:.1f}m wait)")

        phase_cfg = {
            "name": p_name,
            "capture_min": cap_min,
            "wait_min": wait_min,
            "preset_type": preset_type,
        }

        if i == n_phases - 1:
            dur_input = input("  Phase duration in HOURS [auto]: ").strip() or "auto"
            if dur_input.lower() == "auto":
                phase_cfg["loops"] = "auto"
            else:
                dur_h = float(dur_input)
                phase_cfg["duration_h"] = dur_h
                loops_used = math.floor((dur_h * 3600.0) / (total_cycle_min * 60.0))
                remaining_s = max(0.0, remaining_s - loops_used * total_cycle_min * 60.0)
        else:
            dur_h = float(input("  Phase duration in HOURS [48]: ").strip() or "48")
            phase_cfg["duration_h"] = dur_h
            loops_used = math.floor((dur_h * 3600.0) / (total_cycle_min * 60.0))
            remaining_s = max(0.0, remaining_s - loops_used * total_cycle_min * 60.0)

        phases.append(phase_cfg)

    print()
    simulate_multiphase_plan(
        phases,
        start_dt=start_dt,
        end_dt=end_dt,
        initial_delay_s=initial_delay_s,
        dead_time_pct=dt,
        output_job_path=None,
        verbose=True,
    )

    export_choice = input("\nExport this .JOB file now? (Y/n) [Y]: ").strip().lower() or "y"
    if export_choice in ("y", "yes"):
        filename = input("Output filename [holiday_run.JOB]: ").strip() or "holiday_run.JOB"
        simulate_multiphase_plan(
            phases,
            start_dt=start_dt,
            end_dt=end_dt,
            initial_delay_s=initial_delay_s,
            dead_time_pct=dt,
            output_job_path=filename,
            verbose=False,
        )


if __name__ == "__main__":
    if "--interactive" in sys.argv:
        interactive_mode()
        sys.exit(0)

    # Example on your exact holiday window: 2026-12-23 18:00 -> 2027-01-08 14:00 (380 hours)
    start_dt = parse_datetime("2026-12-23", "18:00")
    end_dt = parse_datetime("2027-01-08", "14:00")

    # Example: constant 15-min capture time:
    # - Phase A: 0 min wait (continuous, every 15 min) for the first 48 hours -> 192 files
    # - Phase B: 45 min wait (15m capture + 45m wait = 60m cycle) for the remaining 332 hours -> 332 files
    two_speed_plan = [
        {"name": "A", "capture_min": 15, "wait_min": 0,  "duration_h": 48, "preset_type": "REAL"},
        {"name": "B", "capture_min": 15, "wait_min": 45, "loops": "auto",  "preset_type": "REAL"},
    ]

    generated_job = simulate_multiphase_plan(
        two_speed_plan,
        start_dt=start_dt,
        end_dt=end_dt,
        initial_delay_s=0,
        dead_time_pct=0.0,
        output_job_path=None,
    )

    print("\n2. READY-TO-USE .JOB SCRIPT:\n")
    print(generated_job)
