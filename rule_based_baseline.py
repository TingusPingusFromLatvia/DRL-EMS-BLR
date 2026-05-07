# -*- coding: utf-8 -*-
"""
Rule-based thermostat baseline for 2018 Camry Hybrid energy management.
Compares against DDPG by running the same BDC and Camry model.
"""
import numpy as np
import matplotlib.pyplot as plt
from Camry_model_new import Camry_model

# ── Thermostat parameters ────────────────────────────────────────────────────
SOC_INIT        = 0.65
SOC_LOW         = 0.60   # engine turns ON below this
SOC_HIGH        = 0.80   # engine turns OFF above this
ENG_PWR_SUSTAIN = 30000  # W — fixed engine setpoint when ON (~BSFC sweet spot)

# ── Load BDC ─────────────────────────────────────────────────────────────────
bdc = np.genfromtxt('bdc_output.csv', delimiter=',', skip_header=1)
speed_ms = bdc[:, 1]   # column: speed_ms
N = len(speed_ms)
print(f'Loaded BDC: {N} timesteps, max {speed_ms.max():.2f} m/s, mean {speed_ms.mean():.2f} m/s')

# ── Instantiate model ─────────────────────────────────────────────────────────
camry = Camry_model()

# ── Simulation ────────────────────────────────────────────────────────────────
SOC        = SOC_INIT
engine_on  = False
total_cost = 0.0   # accumulated fuel mass flow (g)
SOC_data   = []
inf_count  = 0

for j in range(N - 1):
    car_spd = speed_ms[j]
    car_a   = speed_ms[j + 1] - speed_ms[j]   # m/s² at 1 Hz

    # Thermostat rule
    if SOC < SOC_LOW:
        engine_on = True
    elif SOC > SOC_HIGH:
        engine_on = False

    Eng_pwr_opt = ENG_PWR_SUSTAIN if engine_on else 0

    out, cost, I = camry.run(car_spd, car_a, Eng_pwr_opt, SOC)

    SOC = float(out['SOC'])
    total_cost += float(cost)
    inf_count  += int(I)
    SOC_data.append(SOC)

# ── Metrics ───────────────────────────────────────────────────────────────────
total_dist_km = np.sum(speed_ms) / 1000.0   # 1 Hz → sum of m/s = metres

# SOC correction: if battery ended lower than it started, charge equivalent
# adds the energy debt back as equivalent fuel (same formula as DDPG script)
soc_correction = (
    (SOC < SOC_INIT)
    * (SOC_INIT - SOC)
    * (201.6 * 6.5) * 3600
    / 42600000 / 0.72
)
fuel_L           = total_cost / 0.72 / 1000 + soc_correction
fuel_per_100km   = fuel_L * (100 / total_dist_km)

print(f'\n{"─"*45}')
print(f'  Rule-based thermostat — results')
print(f'{"─"*45}')
print(f'  Distance         : {total_dist_km:.2f} km')
print(f'  Total fuel       : {fuel_L:.4f} L')
print(f'  Fuel / 100 km    : {fuel_per_100km:.3f} L/100km')
print(f'  Final SOC        : {SOC:.4f}  (started {SOC_INIT:.4f})')
print(f'  Infeasible steps : {inf_count} / {N-1}')
print(f'{"─"*45}')

# ── Plot ──────────────────────────────────────────────────────────────────────
plt.figure()
plt.plot(np.arange(len(SOC_data)), SOC_data)
plt.axhline(SOC_LOW,  color='r', linestyle='--', label=f'SOC_low={SOC_LOW}')
plt.axhline(SOC_HIGH, color='g', linestyle='--', label=f'SOC_high={SOC_HIGH}')
plt.xlabel('Timestep (s)')
plt.ylabel('SOC')
plt.title('Rule-based thermostat — SOC trajectory')
plt.legend()
plt.tight_layout()
plt.savefig('rule_based_soc.png', dpi=150)
print('SOC plot saved to rule_based_soc.png')
