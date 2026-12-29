PHASE 3 — historical SPY GBM, Girsanov & Feynman-Kac

1) Copy phase3_girsanov.py next to phase2_pde_fixed.py in volatility-research-starter.
2) With .venv activated in VS Code:
   python3 -m pip install yfinance
   python3 phase3_girsanov.py

The script downloads SPY daily price history ONLY from 2021-08-05 to 2022-08-05,
saves it under data/ and reuses the saved CSV on future runs.

If the Yahoo download fails due to SSL, first run macOS Python 3.13's
"Install Certificates.command" in Applications > Python 3.13.
Do not disable SSL verification.

Outputs: outputs_pde/phase3_girsanov_results.txt and phase3_spy_daily.csv.

The 2022 option inputs are held from the phase-2 experiment, and no new option
calibration is run in this phase. The code distinguishes the actual historical
volatility estimate from the independently option-calibrated value.
