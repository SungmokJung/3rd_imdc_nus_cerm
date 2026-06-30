"""Clean, self-contained seasonal dengue-forecast pipeline (state/UF level, 26 UFs).

Probabilistic WIS forecasting for the four validation seasons (2022/23 … 2025/26)
under the challenge's leakage rule (data ≤ EW25 of the season year). Starts from a
simple seasonal baseline (config-driven) and grows a model zoo. Imports nothing from
the legacy ``src/dengue_forecast`` package.
"""
